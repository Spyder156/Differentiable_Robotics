"""Allocate one remaining bounded follow-up using the previously signed source-only rule."""
import collections,json,os,subprocess,sys,time
from pathlib import Path
R=Path('/workspace/standard_act')
F=R/'followup'
def read(p):return json.loads(p.read_text())
def write(p,x):
    t=p.with_suffix('.part');t.write_text(json.dumps(x,indent=2));t.replace(p)
def main():
    while not ((R/'wide/native_complete.json').exists() and (R/'neutral_clock/native_complete.json').exists()):
        if (R/'drain').exists():return
        time.sleep(15)
    src=collections.defaultdict(list)
    for p in (R/'runs/source').glob('*/40000/*.json'):
        x=read(p);src[x['arm']].append(x['success'])
    assert sorted(map(len,src.values()))==[40,40,40]
    counts={a:sum(v) for a,v in src.items()}
    choice='seed22' if max(counts.values())>=4 else 'rollin'
    cutoff=read(F/'cutoff.json')['deadline_epoch']-35*60
    est=sum(read(p)['train_wall_seconds'] for p in (R/'models').glob('*_40000_bc.json')) if choice=='seed22' else 0
    # For groups of eight, realized batch wall time is the maximum member runtime.
    # Use all three source rounds and one full paired terminal panel for conservative sizing.
    for prole in ('source','held'):
        for tag in ('native','native_return','geometry_return'):
            for step in ((2500,10000,40000) if prole=='source' else (40000,)):
                rows=list((R/'runs'/prole/tag/str(step)).glob('*.json'))
                est+=sum(read(p)['native_wall_seconds'] for p in rows)/8*1.65
    if choice=='rollin':est=max(est,1800)
    if not (F/'selection.json').exists():
        write(F/'selection.json',dict(selected=choice,source_success=counts,source_n=40,remaining_seconds=cutoff-time.time(),
                                      estimate_seconds=est,go=(cutoff-time.time())>1.15*est+300,utc=time.time()))
    sel=read(F/'selection.json');assert sel['selected']==choice
    if not sel['go']:
        write(F/'complete.json',dict(selected=choice,skipped='remaining pre-drain window below conservatively measured full cohort'));return
    folder=F/choice;folder.mkdir(exist_ok=True)
    arg={'seed22':'replication.py','rollin':'rollin_actor.py'}[choice]
    env=os.environ.copy()
    if choice=='seed22':env.update(ACT_FIT_SEED='22',ACT_STUDY_ROOT=str(folder))
    if not (folder/'native_complete.json').exists():
        with (F/(choice+'.log')).open('a') as f:subprocess.run([sys.executable,'-u',str(F/'code'/arg)],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    write(F/'complete.json',dict(selected=choice,result=read(folder/'native_complete.json')))
if __name__=='__main__':main()
