"""Archive and retire only a specifically receipted temporary evaluation pod."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import subprocess
import time

ROOT = Path('/media/raghav/HardDrive1/ActionTokenisation')
STUDY = ROOT / 'full_chunks_dec25'
WORKERS = {'worker':'aktok-rollouts-dec25','secondary':'aktok-forecast-dec25','vision':'aktok-vision-dec25','contact_worker':'aktok-contact-dec25'}
SSH = 'ssh -o BatchMode=yes -o ConnectTimeout=10 -i ~/.runpod/ssh/runpodctl-ssh-key'


def api(query):
    result = subprocess.run(['bash','probe/rp.sh',query],check=True,capture_output=True,text=True,timeout=45)
    doc = json.loads(result.stdout)
    if doc.get('errors'):
        messages = [str(e.get('message','')).lower() for e in doc['errors']]
        if query.startswith('{pod(') and all('pod' in m and ('not found' in m or 'does not exist' in m) for m in messages):
            return {'pod':None}
        raise RuntimeError(str(doc['errors']))
    return doc['data']


def delay_until(timestamp):
    while True:
        left=timestamp-time.time()
        if left<=0:return
        time.sleep(min(45,left))


def archive(folder, address, timeout):
    if address is None:
        raise RuntimeError('No SSH endpoint is available')
    destination=folder/'final';destination.mkdir(parents=True,exist_ok=True)
    # Preserve only safe symlinks. In particular, never follow an alias to the
    # entire simulation installation or a second copy of a checkpoint library.
    subprocess.run(['rsync','-rlt','--safe-links','--partial','--timeout=30','--exclude=cache/',
        '--exclude=foundation_scale/windows/','--exclude=foundation/assets/','--exclude=foundation/upstream/','--exclude=*.partial','--exclude=native_runtime/cpu/','--exclude=native_runtime/torch-cpu.whl',
        '-e',SSH+' -p '+str(address['publicPort']),
        'root@'+address['ip']+':/workspace/aktok/multichunk/',str(destination)+'/'],check=True,timeout=timeout)


def finish(wait,worker,archive_only=False):
    folder=STUDY/worker;receipt=json.loads((folder/'pod.json').read_text())
    pod=receipt['pod'];uid=pod['id']
    if pod['name']!=WORKERS[worker] or receipt['study']!='full_chunks_dec25' or uid=='irm18g4r43vnmm':
        raise RuntimeError('Temporary worker receipt mismatch')
    deadline=datetime.fromisoformat(receipt['deadline_utc']).timestamp()
    if wait:delay_until(deadline-360)
    with (folder/'retire.mutex').open('a') as mutex:
        fcntl.flock(mutex,fcntl.LOCK_EX)
        q='{pod(input:{podId:'+json.dumps(uid)+'}){id name runtime{ports{privatePort publicPort isIpPublic ip}}}}'
        current=api(q)['pod']
        if current is None:return
        if current['id']!=uid or current['name']!=pod['name']:raise RuntimeError('Worker ownership changed')
        ports=(current.get('runtime') or {}).get('ports',[])
        address=next((x for x in ports if x['privatePort']==22 and x['isIpPublic']),None)
        status=[]
        def capture(limit):
            try:
                archive(folder,address,limit);status.append('ok')
            except (RuntimeError,subprocess.SubprocessError) as exc:
                status.append(str(exc))
            with (folder/'retirement.log').open('a') as f:
                f.write(datetime.now(timezone.utc).isoformat()+' archive '+status[-1]+'\n')
        if archive_only:
            capture(300)
            if status[-1]!='ok':raise RuntimeError('Incremental archive did not finish')
            return
        if wait:
            capture(275);delay_until(deadline-30);capture(30);delay_until(deadline)
        else:
            capture(300)
            if status[-1]!='ok' and time.time()<deadline:
                raise RuntimeError('Pre-deadline archive incomplete. Worker remains available.')
        api('mutation {podTerminate(input:{podId:'+json.dumps(uid)+'})}')
        for _ in range(20):
            if api(q)['pod'] is None:
                stamp=datetime.now(timezone.utc).isoformat()
                with (ROOT/'runpod_ledger.log').open('a') as f:
                    f.write(stamp+' TERMINATE '+uid+' verified absent full_chunks_dec25 archive='+('ok' if status[-1]=='ok' else 'incomplete')+'\n')
                (folder/'terminated.json').write_text(json.dumps(dict(id=uid,name=pod['name'],verified_absent_utc=stamp,archive=status),indent=2))
                return
            time.sleep(3)
        raise RuntimeError('Termination has not been confirmed')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group();g.add_argument('--at-deadline',action='store_true');g.add_argument('--archive-only',action='store_true')
    p.add_argument('--worker',choices=WORKERS,default='worker')
    args=p.parse_args();finish(args.at_deadline,args.worker,args.archive_only)
