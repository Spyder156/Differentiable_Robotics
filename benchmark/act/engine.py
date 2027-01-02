"""Per-rung independent source returns then paired held whole tasks, with resumable group receipts."""
import os,json,time,hashlib
from pathlib import Path
import numpy as np,torch
from fit import R,ARMS,SEED,weights,sha,dump
from model import Policy
from physical import init_pool,collect
from credit import apply
from validation import val
from fit import Bank
def read(p):return json.loads(p.read_text())
def subset(m):
    names={id(p) for p in m.return_params()}
    return {k:p.detach().cpu() for k,p in m.named_parameters() if id(p) in names}
def load(path):
    c=torch.load(path,map_location='cpu',weights_only=True);m=Policy(c['arm'],'cuda').cuda().eval()
    missing,unknown=m.load_state_dict(c['state'],strict=False);assert not unknown and all(n.startswith('route_') for n in missing)
    return m
def stored(out,c):
    p=out/(c['id']+'.npz');j=read(p.with_suffix('.json'));assert sha(p)==j['raw_sha256']
    with np.load(p) as d:
        x={k:d[k] for k in ('body','launch','z','zlp','optional','age','left','due','renew','clp','owner')}
        if 'prefix_body' in d:x['prefix_body']=d['prefix_body']
        if 'anchor_0' in d:x['anchor']=tuple(torch.from_numpy(d[f'anchor_{i}']).cuda() if f'anchor_{i}' in d else None for i in range(7))
    return x|dict(success=j['success'],case=c)
def source(step,index,cases,ens,pool,goals):
    for arm in ARMS:
        bc=R/'models'/f'{arm}_{step}_bc.pt';dst=R/'models'/f'{arm}_{step}.pt'
        if dst.with_suffix('.json').exists():continue
        m=load(bc);checkpoint=sha(bc);base=checkpoint;ro=torch.optim.AdamW(m.return_params(),lr=3e-4,weight_decay=0)
        out=R/'runs'/'source'/arm/str(step);ledger=R/'return'/f'{arm}_{step}';ledger.mkdir(parents=True,exist_ok=True)
        for group_idx in range(0,len(cases),len(ens)):
            group=cases[group_idx:group_idx+len(ens)];mark=ledger/f'group_{group_idx}.json';saved=mark.with_suffix('.pt')
            if mark.exists():
                if arm!='native':
                    d=torch.load(saved,map_location='cpu',weights_only=False);m.load_state_dict(d['delta'],strict=False);ro.load_state_dict(d['opt']);checkpoint=sha(saved)
                continue
            if (R/'drain').exists():raise SystemExit('scoped drain')
            missing=[c for c in group if not (out/(c['id']+'.json')).exists()]
            if missing:collect(m,missing,ens[:len(missing)],pool,index,'source',out,checkpoint,goals)
            if arm!='native':
                tr=[stored(out,c) for c in group];info=apply(m,tr,ro)
                weights(saved,dict(delta=subset(m),opt=ro.state_dict()));checkpoint=sha(saved)
            else:info=dict(imitation_control=True,source_returns_unused=True)
            dump(mark,dict(stage=step,group=group_idx,source_parent=base,after=checkpoint,cases=[c['id'] for c in group],**info))
        if arm!='native':
            weights(R/'return'/f'{arm}_{step}_delta.pt',subset(m))
            weights(dst,dict(state={k:v.cpu() for k,v in m.state_dict().items()},arm=arm,step=step,seed=SEED))
        else:os.link(bc,dst) if not dst.exists() else None
        reward_gpu=sum(read(p).get('return_update_gpu_seconds',0.) for p in (R/'return').glob(f'{arm}_*/group_*.json') if int(p.parent.name.rsplit('_',1)[1])<=step)
        dump(dst.with_suffix('.json'),dict(**{k:v for k,v in read(bc.with_suffix('.json')).items() if k!='sha256'},sha256=sha(dst),cumulative_return_gpu_seconds=reward_gpu,total_training_gpu_seconds=read(bc.with_suffix('.json'))['train_gpu_seconds']+reward_gpu,imitation_parent=base,native_source_trials=len(cases),return_updates=(0 if arm=='native' else len(list(ledger.glob('*.json')))),source_groups={p.name:sha(p) for p in ledger.glob('*.json')}))
        del m,ro;torch.cuda.empty_cache()
def held(step,index,cases,ens,pool,goals,cadence=10,alternative=None):
    arms={'fixed100':('native',),'geometry_fixed10':('geometry_return',),'sample_learned':('native_return',),'sample_zero':('native_return',)}.get(alternative,ARMS)
    for arm in arms:
        path=R/'models'/f'{arm}_{step}.pt';m=load(path);ch=sha(path)
        if alternative is None and not (R/'profiles'/f'validation_{arm}_{step}.json').exists():
            val(m,step,_val_bank)
        out=R/'runs'/(alternative or 'held')/arm/str(step)
        for g in range(0,len(cases),len(ens)):
            if (R/'drain').exists():raise SystemExit('scoped drain')
            part=[c for c in cases[g:g+len(ens)] if not (out/(c['id']+'.json')).exists()]
            if part:collect(m,part,ens[:len(part)],pool,index,(alternative or 'held'),out,ch,goals,cadence=cadence,force_fixed=(alternative=='geometry_fixed10'),sample_mode=({'sample_zero':'zero','sample_learned':'learned'}.get(alternative)))
        del m;torch.cuda.empty_cache()
def wait(path):
    while not path.exists():
        if (R/'drain').exists():raise SystemExit('drain')
        time.sleep(6)
def main():
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    wait(R/'sim.ready');wait(R/'profiles/budgets.json');schedule=read(R/'profiles/budgets.json')['checkpoints']
    src=read(R/'registry/source_starts.json')['cases'];test=read(R/'registry/held.json')['cases'];goals=read(R/'stats.json')['goals']
    wait(R/'profiles'/f'fit_{schedule[0]}.ready');global _val_bank;_val_bank=Bank(R,only_split='validation');pool,ens=init_pool(8)
    try:
        for j,step in enumerate(schedule):
            wait(R/'profiles'/f'fit_{step}.ready');cases=[c for c in src if c['layout']==(3,13,23)[j]]
            assert len(cases)==40 and len(test)==80
            source(step,j,cases,ens,pool,goals)
            held(step,j,test,ens,pool,goals)
            dump(R/'profiles'/f'source_{step}.ready',dict(step=step,source=120,held=240))
        dump(R/'profiles/main_native.json',dict(source=360,held=720,checkpoints=schedule))
        for name in ('geometry_fixed10','fixed100','sample_zero','sample_learned'):
            held(schedule[-1],len(schedule)-1,test,ens,pool,goals,cadence=(100 if name=='fixed100' else 10),alternative=name)
        dump(R/'profiles/native_complete.json',dict(source=360,primary_held=720,sensitivity=320))
    finally:
        list(pool.map(lambda s:s.close(),ens));pool.shutdown()
if __name__=='__main__':main()
