"""Share a bounded pair of original-worker simulator slots across the preregistered assays."""
import argparse
import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

from panels import cohort


def scopes(root):
    enrollment=cohort(root);parts={}
    def add(name,stage,include=lambda key,idx:True):
        parts[name]=[root/k/(i+'.npz')for k,rows in enrollment.items() if k.startswith(stage+'/')for i in rows if include(k,i)]
    add('literal','literal');add('intact_core','intact',lambda k,i:'/qualification/'in k or ('/final/'in k and ('_t00_'in i or '_t04_'in i)))
    add('intact_stress','intact',lambda k,i:'/stress/'in k)
    for n in [2,6,8,1,3,5,7,9]:add('intact_clean_'+str(n),'intact',lambda k,i,n=n:'/final/'in k and f'_t{n:02d}_'in i)
    add('cost_confirmation','rate_replication');add('reserve','reserve');add('bridge','bridge')
    add('opposite','stress',lambda k,i:k.endswith('turn_11_opposite'));return parts


def count(ps):return sum(p.exists()for p in ps)


def ready(study,root,parts):
    H=root.parent
    def complete(name):return bool(parts[name]) and count(parts[name])==len(parts[name])
    if not parts[study] or complete(study):return False
    if study=='literal':return (H/'curvature/models/family_11_9600.json').exists()
    if study=='intact_core':return (H/'intact/models/family_11_2400.json').exists()
    if study=='reserve':return complete('intact_core') and (root/'reserve/joint_release.json').exists()
    if study=='cost_confirmation':return complete('intact_core') and (root/'cost_confirmation.json').exists()
    if study=='opposite':return complete('intact_core') and len(list((root/'stress/9600/tapes/turn_11_live').glob('*.json')))==24
    if study=='bridge':return complete('intact_core') and complete('cost_confirmation') and (H/'bridge/models/family_11_2400.json').exists()
    return complete('intact_core') and complete('cost_confirmation')


def main(a):
    root=a.out;order=['literal','intact_core','reserve','cost_confirmation','opposite','bridge','intact_stress']+['intact_clean_'+str(i)for i in (2,6,8,1,3,5,7,9)]
    log=root/'auxiliary_dispatch.jsonl';auth=root/'authorizations'/'models_memory_release.json';last={}
    while time.time()<a.until:
        if not auth.is_file() or len(list((root/'native_rate/final/9600').glob('trials/*/*.npz')))<240:
            time.sleep(10);continue
        parts=scopes(root);available=[name for name in order if ready(name,root,parts) and time.time()-last.get(name,0)>30]
        if not available:
            time.sleep(12);continue
        name=available[0];last[name]=time.time();section='main' if name in ('cost_confirmation','opposite') else 'supplement'
        if name=='bridge':section='bridge'
        if name=='reserve':section='reserve'
        remote='/tmp/aktok_fair_motion_'+section
        args=[sys.executable,'-u',str(Path(__file__).with_name('transport.py')),'--name',name,'--study',name,'--remote',remote,'--out',str(root),
              '--identity',str(a.identity),'--host',a.host,'--ssh-port',str(a.ssh_port),'--native-port',str(a.port),'--width',str(a.width),'--until',str(a.until)]
        before=count(parts[name]);start=datetime.datetime.now(datetime.timezone.utc).isoformat();res=subprocess.run(args)
        row=dict(study=name,start_utc=start,end_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),new=count(parts[name])-before,
                 total=count(parts[name]),enrolled=len(parts[name]),returncode=res.returncode)
        with log.open('a')as f:f.write(json.dumps(row)+'\n');print(json.dumps(row),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--identity',type=Path,required=True);p.add_argument('--host',required=True)
    for k in ('ssh-port','port','width','until'):p.add_argument('--'+k,type=int,required=True)
    main(p.parse_args())
