"""A separate, independently outcome-trained ACT timing law over all 100 issued commands."""
import hashlib,json,os,time
import torch
from engine import read,stored,subset,load,wait
from fit import R,dump,sha,weights
from credit import apply
from physical import init_pool,collect

W=R/'wide'
METHODS=('native','native_return','geometry_return','geometry_wide')

def executor_digest(model):
    excluded={id(p) for p in model.return_params()}
    excnames={k for k,p in model.named_parameters() if id(p) in excluded}
    h=hashlib.sha256()
    for key,tensor in sorted(model.state_dict().items()):
        if key not in excnames:
            h.update(key.encode());h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def wide_start(snapshot,previous):
    model=load(snapshot);digest=executor_digest(model);current=model.state_dict()
    if previous:
        prior=torch.load(previous,map_location='cpu',weights_only=True)['state']
        with torch.no_grad():
            for key,t in current.items():
                if key.startswith('route_'):t.copy_(current[key[6:]]+(prior[key]-prior[key[6:]]).to(t.device))
                elif key.startswith(('prior.','ref.')):t.copy_(prior[key])
    else:
        # At the very first rung the source start must have identically zero prior and no return addend.
        assert all(torch.equal(v,current[k[6:]]) for k,v in current.items() if k.startswith('route_'))
        assert model.prior.weight.count_nonzero()==0 and model.prior.bias.count_nonzero()==0
    assert digest==executor_digest(model)
    return model,digest

def train_stage(step,index,previous,cases,engines,pool,goals):
    snapshot=R/'models'/f'geometry_return_{step}_bc.pt'
    path=W/'models'/f'geometry_wide_{step}.pt'
    if path.with_suffix('.json').exists():
        assert sha(path)==read(path.with_suffix('.json'))['sha256']
        return path
    model,digest=wide_start(snapshot,previous);parent=sha(snapshot);checkpoint=parent
    optimizer=torch.optim.AdamW(model.return_params(),lr=3e-4,weight_decay=0)
    out=W/'runs/source'/str(step);ledger=W/'return'/str(step);ledger.mkdir(parents=True,exist_ok=True)
    initial_law=ledger/'initial_law.pt'
    if not initial_law.exists():weights(initial_law,dict(parameters=subset(model),imitation_parent_sha256=parent,previous_sha256=sha(previous) if previous else None))
    checkpoint=sha(initial_law)
    for start in range(0,len(cases),len(engines)):
        if (R/'drain').exists():raise SystemExit('scoped drain')
        group=cases[start:start+len(engines)];mark=ledger/f'group_{start}.json';saved=mark.with_suffix('.pt')
        if mark.exists():
            ck=torch.load(saved,map_location='cpu',weights_only=False);model.load_state_dict(ck['delta'],strict=False)
            optimizer.load_state_dict(ck['optimizer']);checkpoint=sha(saved);continue
        missing=[c for c in group if not (out/(c['id']+'.json')).exists()]
        if missing:collect(model,missing,engines[:len(missing)],pool,index,'source',out,checkpoint,goals,episode_budget=True)
        rows=[stored(out,c)|dict(wide_horizon=c['horizon']) for c in group]
        before=checkpoint
        for c in group:assert read(out/(c['id']+'.json'))['checkpoint_sha256']==before
        result=apply(model,rows,optimizer)
        weights(saved,dict(delta=subset(model),optimizer=optimizer.state_dict()));checkpoint=sha(saved)
        dump(mark,dict(parent=parent,before=before,after=checkpoint,**result))
    assert executor_digest(model)==digest
    weights(path,dict(state={k:v.cpu() for k,v in model.state_dict().items()},arm='geometry_return',step=step,seed=11))
    dump(path.with_suffix('.json'),dict(sha256=sha(path),executor_sha256=digest,imitation_parent=parent,
            initial_law_sha256=sha(initial_law),previous_wide_sha256=sha(previous) if previous else None,source_cases=len(cases),updates=len(list(ledger.glob('*.json')))))
    return path

def fresh_roster():
    base=read(R/'registry/held.json')['cases'];result=[]
    for layout in (25,49):
        for c in base:
            if c['layout']!=17:continue
            cid=f"{c['suite']}_t{c['task']:02d}_i{layout:02d}"
            noise=int.from_bytes(hashlib.sha256(('full-act-wide/'+cid).encode()).digest()[:4],'little')
            result.append(c|dict(id=cid,noise=noise,layout=layout))
    assert len(result)==80
    return result

def main():
    for d in ('models','return','runs','logs','profiles'):(W/d).mkdir(parents=True,exist_ok=True)
    roster=fresh_roster();dump(W/'roster.json',dict(cases=roster,methods=METHODS))
    wait(R/'profiles/native_complete.json')
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    stages=read(R/'profiles/budgets.json')['checkpoints'];source=read(R/'registry/source_starts.json')['cases'];goals=read(R/'stats.json')['goals']
    pool,engines=init_pool(8,base_port=33820,evidence_root=W)
    try:
        prior=None
        for j,step in enumerate(stages):
            cases=[c for c in source if c['layout']==(3,13,23)[j]];assert len(cases)==40
            prior=train_stage(step,j,prior,cases,engines,pool,goals)
        paths={arm:R/'models'/f'{arm}_{step}.pt' for arm in METHODS[:-1]};paths['geometry_wide']=prior
        locked=dict(weights={a:sha(p) for a,p in paths.items()},roster=sha(W/'roster.json'),protocol=sha(W/'code/wide_protocol.json'),ordered=list(METHODS))
        if (W/'weight_lock.json').exists():assert read(W/'weight_lock.json')==locked
        else:dump(W/'weight_lock.json',locked)
        for arm,path in paths.items():
            m=load(path);out=W/'runs/held'/arm
            for start in range(0,len(roster),len(engines)):
                if (R/'drain').exists():raise SystemExit('scoped drain')
                group=[c for c in roster[start:start+len(engines)] if not (out/(c['id']+'.json')).exists()]
                if group:collect(m,group,engines[:len(group)],pool,2,'wide_held',out,locked['weights'][arm],goals,episode_budget=arm=='geometry_wide')
            del m;torch.cuda.empty_cache()
        dump(W/'native_complete.json',dict(source=120,held=320))
    finally:
        list(pool.map(lambda s:s.close(),engines));pool.shutdown()
if __name__=='__main__':main()
