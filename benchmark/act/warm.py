"""Delay the first native return wave to a competent imitation motor, keeping all physical returns."""
import hashlib,time
import torch
from fit import R,dump,sha,weights
from engine import read,load,stored,subset,wait
from physical import init_pool,collect
from credit import apply
F=R/'warm';ARMS=('native_return','geometry_return')
def digest_motor(model):
    h=hashlib.sha256()
    for key,value in sorted(model.state_dict().items()):
        if not key.startswith(('prior.','ref.','route_')):
            h.update(key.encode());h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()
def enroll():
    rows=[]
    for layout in (28,44):
        for c in read(R/'registry/held.json')['cases']:
            if c['layout']!=17:continue
            cid=c['id'].replace('_i17',f'_i{layout}')
            noise=int.from_bytes(hashlib.sha256(('act-warm-held/'+cid).encode()).digest()[:4],'little')
            rows.append(c|dict(id=cid,layout=layout,noise=noise))
    assert len(rows)==80
    return rows
def start(arm,step,previous):
    base=R/'models'/f'{arm}_{step}_bc.pt'
    parent=torch.load(previous or (R/'models'/f'{arm}_2500_bc.pt'),map_location='cpu',weights_only=True)['state']
    m=load(base);initial=digest_motor(m);values=m.state_dict()
    with torch.no_grad():
        for name,v in values.items():
            if name.startswith(('prior.','ref.')):v.copy_(parent[name])
            elif name.startswith('route_'):
                if previous:v.copy_(values[name[6:]]+(parent[name]-parent[name[6:]]).to(v.device))
                else:v.copy_(values[name[6:]])
    assert initial==digest_motor(m)
    return m,initial,base
def wave(arm,stage,step,cases,previous,engines,pool,goals):
    name=f'{arm}_wave{stage}';out=F/'runs/source'/name;ledger=F/'return'/name;ledger.mkdir(parents=True,exist_ok=True)
    path=F/'models'/f'{name}.pt'
    if path.with_suffix('.json').exists():assert sha(path)==read(path.with_suffix('.json'))['sha256'];return path
    m,initial,base=start(arm,step,previous);optimizer=torch.optim.AdamW(m.return_params(),lr=.0003,weight_decay=0)
    start_law=ledger/'initial_law.pt'
    if not start_law.exists():weights(start_law,dict(parameters=subset(m),imitation_parent_sha256=sha(base),previous_sha256=sha(previous) if previous else None))
    checkpoint=sha(start_law)
    for i in range(0,40,8):
        if (R/'drain').exists():raise SystemExit('scoped drain')
        group=cases[i:i+8];mark=ledger/f'group_{i}.json';saved=mark.with_suffix('.pt')
        if mark.exists():
            ck=torch.load(saved,map_location='cpu',weights_only=False);m.load_state_dict(ck['delta'],strict=False);optimizer.load_state_dict(ck['opt']);checkpoint=sha(saved);continue
        want=[c for c in group if not (out/(c['id']+'.json')).exists()]
        if want:collect(m,want,engines[:len(want)],pool,stage,'source',out,checkpoint,goals)
        for c in group:assert read(out/(c['id']+'.json'))['checkpoint_sha256']==checkpoint
        result=apply(m,[stored(out,c) for c in group],optimizer);weights(saved,dict(delta=subset(m),opt=optimizer.state_dict()))
        dump(mark,dict(before=checkpoint,after=sha(saved),**result));checkpoint=sha(saved)
    assert initial==digest_motor(m)
    weights(path,dict(arm=arm,state={k:v.cpu() for k,v in m.state_dict().items()},step=step,seed=11))
    dump(path.with_suffix('.json'),dict(sha256=sha(path),imitation_parent=sha(base),initial_law=sha(start_law),executor=initial,source_cases=40,updates=5,milestone=step,previous=sha(previous) if previous else None))
    return path
def main():
    for n in ('models','runs','return','profiles','logs'):(F/n).mkdir(exist_ok=True,parents=True)
    roster=enroll();dump(F/'roster.json',dict(cases=roster))
    wait(R/'intermediate_timing/native_complete.json')
    deadline=read(R/'followup/cutoff.json')['deadline_epoch']-35*60
    if not (F/'allocation.json').exists():dump(F/'allocation.json',dict(start=(deadline-time.time())>=75*60,remaining_before_drain_seconds=deadline-time.time()))
    if not read(F/'allocation.json')['start']:
        dump(F/'native_complete.json',dict(source=0,held=0,skipped='Predeclared minimum remaining predrain time unavailable'));return
    src=read(R/'registry/source_starts.json')['cases'];goals=read(R/'stats.json')['goals'];torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    pool,engines=init_pool(8,base_port=33880,evidence_root=F)
    try:
        methods={}
        for arm in ARMS:
            prev=None
            for j,(step,layout) in enumerate(((10000,3),(10000,13),(40000,23))):
                cs=[c for c in src if c['layout']==layout];assert len(cs)==40
                prev=wave(arm,j,step,cs,prev,engines,pool,goals)
            methods[arm+'_original']=R/'models'/f'{arm}_40000.pt';methods[arm+'_warm']=prev
        lock=dict(weights={k:sha(p) for k,p in methods.items()},roster=sha(F/'roster.json'),protocol=sha(F/'code/warm_protocol.json'),source={p.stem:sha(p) for p in (F/'models').glob('*.json')})
        if (F/'weight_lock.json').exists():assert read(F/'weight_lock.json')==lock
        else:dump(F/'weight_lock.json',lock)
        for name,path in methods.items():
            m=load(path);out=F/'runs/held'/name
            for i in range(0,80,8):
                if (R/'drain').exists():raise SystemExit('scoped drain')
                group=[c for c in roster[i:i+8] if not (out/(c['id']+'.json')).exists()]
                if group:collect(m,group,engines[:len(group)],pool,2,'warm_held',out,lock['weights'][name],goals)
            del m;torch.cuda.empty_cache()
        dump(F/'native_complete.json',dict(source=240,held=320))
    finally:list(pool.map(lambda s:s.close(),engines));pool.shutdown()
if __name__=='__main__':main()
