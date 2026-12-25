"""Archive and retire only the specifically receipted temporary evaluation pod."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time

ROOT = Path('/media/raghav/HardDrive1/ActionTokenisation')
STUDY = ROOT / 'full_chunks_dec25'
WORKERS = {'worker':'aktok-rollouts-dec25','secondary':'aktok-forecast-dec25','vision':'aktok-vision-dec25'}
SSH = 'ssh -o BatchMode=yes -o ConnectTimeout=10 -i ~/.runpod/ssh/runpodctl-ssh-key'


def api(query):
    out=subprocess.run(['bash','probe/rp.sh',query],check=True,capture_output=True,text=True,timeout=75)
    doc=json.loads(out.stdout)
    if doc.get('errors'):raise RuntimeError(str(doc['errors']))
    return doc['data']


def finish(wait,worker):
    folder=STUDY/worker
    state=json.loads((folder/'pod.json').read_text())
    pod=state['pod'];uid=pod['id']
    if pod['name']!=WORKERS[worker] or state['study']!='full_chunks_dec25' or uid=='irm18g4r43vnmm':
        raise RuntimeError('Temporary worker receipt mismatch')
    if wait:
        deadline=datetime.fromisoformat(state['deadline_utc'])
        while datetime.now(timezone.utc)<deadline:
            time.sleep(min(45,max(.1,(deadline-datetime.now(timezone.utc)).total_seconds())))
    query='{pod(input:{podId:'+json.dumps(uid)+'}){id name runtime{ports{privatePort publicPort isIpPublic ip}}}}'
    owned=api(query)['pod']
    if owned is None:return
    if owned['id']!=uid or owned['name']!=pod['name']:raise RuntimeError('Worker ownership changed')
    ports=(owned.get('runtime') or {}).get('ports',[])
    address=next((p for p in ports if p['privatePort']==22 and p['isIpPublic']),None)
    if address:
        destination=folder/'final'
        destination.mkdir(parents=True,exist_ok=True)
        subprocess.run(['rsync','-aL','--exclude','cache/','--exclude','*.partial',
                        '-e',SSH+' -p '+str(address['publicPort']),
                        'root@'+address['ip']+':/workspace/aktok/multichunk/',str(destination)+'/'],
                       check=True,timeout=600)
    api('mutation {podTerminate(input:{podId:'+json.dumps(uid)+'})}')
    for _ in range(12):
        if api(query)['pod'] is None:
            with (ROOT/'runpod_ledger.log').open('a') as f:
                f.write(datetime.now(timezone.utc).isoformat()+' TERMINATE '+uid+' verified absent full_chunks_dec25\n')
            return
        time.sleep(5)
    raise RuntimeError('Termination has not been confirmed')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--at-deadline',action='store_true')
    p.add_argument('--worker',choices=WORKERS,default='worker')
    args=p.parse_args();finish(args.at_deadline,args.worker)
