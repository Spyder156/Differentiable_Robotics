"""Lifecycle for the dedicated, single-use full standard ACT worker."""
import importlib.util,json,subprocess,sys,time
from pathlib import Path
repo=Path(__file__).resolve().parents[2]
s=importlib.util.spec_from_file_location('base',repo/'sim/full_pi_pilot/worker.py')
base=importlib.util.module_from_spec(s);s.loader.exec_module(base)
base.STUDY=base.STUDY.parent/'libero_backend_v1'/'act'
base.STATE=base.STUDY/'worker';base.NAME='libero-standard-act-20270102';base.SERVICE='libero-standard-act-cap.service'
base.SKU='NVIDIA GeForce RTX 4090';base.HOURS=10;base.MAX_RATE=.90
def ledger(event,ident):
    import fcntl
    line=f'{base.utc()} {event} {ident} {base.NAME}\n'
    for destination in [base.STUDY.parent/'runpod_ledger.log',base.STUDY.parent.parent/'runpod_ledger.log']:
        with destination.open('a+') as f:
            fcntl.flock(f,fcntl.LOCK_EX);f.seek(0)
            if f' {event} {ident} {base.NAME}\n' not in f.read():f.write(line)
base.ledger=ledger
def create():
    api=base.graphql
    def scoped(query):
        if 'podFindAndDeployOnDemand' in query:query=query.replace('minMemoryInGb:120','minMemoryInGb:48').replace('volumeInGb:310','volumeInGb:140')
        return api(query)
    base.graphql=scoped;base.create();r=base.read('receipt.json');r['volume_gb']=140;base.save('receipt.json',r)
def guard():
    while True:
        with base.lock():
            if (base.STATE/'retired.json').exists():return
            if (base.STATE/'clock.json').is_file():
                c=base.read('clock.json');left=c['deadline_epoch']-time.time();h=base.STATE/'activity.json'
                if (base.STUDY/'verified.json').exists() and (base.STUDY/'volume/verified.json').exists() and (base.STUDY/'neutral_clock/verified.json').exists() and (base.STUDY/'action_credit/verified.json').exists():
                    base.close('ACT primary and supplemental studies independently archived, final source-budget admission or completion verified');return
                if left<=90:base.close('hard 10-hour cap');return
                if time.time()>c['deadline_epoch']-10*3600+30*60 and (not h.exists() or time.time()-h.stat().st_mtime>30*60):
                    base.close('thirty minutes without verified work progress');return
                if left<35*60:
                    try:subprocess.run(['bash',str(repo/'benchmark/act/host.sh'),'touch /workspace/standard_act/drain'],timeout=15)
                    except subprocess.TimeoutExpired:pass
        time.sleep(15)
if __name__=='__main__':
    key=sys.argv[1]
    if key=='guard':guard()
    else:
        with base.lock():
            if key=='create':create()
            elif key=='address':base.address()
            elif key=='retire':base.close('scoped owner release')
