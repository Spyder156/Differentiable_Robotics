"""Native terminal-only updates from verified successful tape prefixes. No teacher actions enter a score."""
from collections import deque
from pathlib import Path
import hashlib,json
import numpy as np,torch
from fit import R,dump,weights,sha
from engine import read,subset,load,stored
from physical import init_pool,collect
from credit import apply
F=R/'followup/rollin';TEACHER=R/'followup/teacher'
ARMS=('native_return','geometry_return')
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def check_tape(row,sim):
    out=dict(case_id=row['case_id'],matches={},terminal=False)
    path=TEACHER/(row['case_id']+'.npz');assert sha(path)==row['tape_sha256']
    with np.load(path) as d:
        obs=sim.fresh_reset(row['suite'],row['task'],row['layout'])
        init=[sim.fingerprint(),*(digest(obs[k]) for k in ('img','wrist','state'))]
        out['matches']['initial']=init==d['initial'].tolist()
        out['initial_per_field']=[a==b for a,b in zip(init,d['initial'])]
        for t,a in enumerate(d['actions']):
            if t in d['cuts']:
                j=int(np.flatnonzero(d['cuts']==t)[0]);out['matches'][str(t)]=bool(digest(obs['img'])==d['front'][j] and digest(obs['wrist'])==d['wrist'][j] and np.array_equal(obs['state'],d['q'][j]))
            obs=sim.step(a)
            if obs['done']:break
        sim._send(dict(cmd='act_goal'));out['terminal']=bool(all(sim._recv()))
        out['actual_controls']=t+1;out['expected_controls']=len(d['actions'])
    out['eligible']=all(out['matches'].values()) and len(out['matches'])==4 and out['terminal'] and out['actual_controls']==out['expected_controls']
    return out
def open_prefix(c,sim,obs,initial):
    path=TEACHER/(c['teacher_id']+'.npz')
    with np.load(path) as d:
        assert initial==d['initial'][0] and digest(obs['img'])==d['initial'][1] and digest(obs['wrist'])==d['initial'][2] and digest(obs['state'])==d['initial'][3]
        cut=len(d['actions'])-c['remaining'];j=int(np.flatnonzero(d['cuts']==cut)[0]);past=deque(maxlen=4)
        for a in d['actions'][:cut]:
            past.append(obs);obs=sim.step(a);assert not obs['done']
        assert digest(obs['img'])==d['front'][j] and digest(obs['wrist'])==d['wrist'][j] and np.array_equal(obs['state'],d['q'][j])
        return obs,list(past),cut
def native_case(row,remaining):
    digest_value=hashlib.sha256(('act-rollin/'+row['case_id']+'/'+str(remaining)).encode()).digest()
    return dict(suite=row['suite'],task=row['task'],layout=16,id=row['case_id']+f'_r{remaining}',teacher_id=row['case_id'],remaining=remaining,
                noise=int.from_bytes(digest_value[:4],'little'),horizon={'spatial':220,'object':280,'goal':300,'10':520}[row['suite']])
def fresh():
    rows=[]
    for layout in (11,37):
        for c in read(R/'registry/held.json')['cases']:
            if c['layout']!=17:continue
            cid=c['id'].replace('_i17',f'_i{layout}')
            rows.append(c|dict(id=cid,layout=layout,noise=int.from_bytes(hashlib.sha256(('rollin-held/'+cid).encode()).digest()[:4],'little')))
    assert len(rows)==80;return rows
def main():
    for d in ('models','runs','return','profiles','logs'):(F/d).mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    teacher=read(TEACHER/'manifest.json')['eligible'];assert len(teacher)==28
    roster=fresh();dump(F/'roster.json',dict(cases=roster));goals=read(R/'stats.json')['goals']
    pool,engines=init_pool(8,base_port=33840,evidence_root=F)
    try:
        qualification=F/'profiles/teacher_qualification.json'
        if not qualification.exists():
            rows=[]
            for i in range(0,len(teacher),len(engines)):
                rows+=list(pool.map(check_tape,teacher[i:i+len(engines)],engines))
            dump(qualification,dict(rows=rows,eligible=sum(r['eligible'] for r in rows)))
        qa=read(qualification);keys={r['case_id'] for r in qa['rows'] if r['eligible']};qualified=[r for r in teacher if r['case_id'] in keys]
        if not qualified:
            dump(F/'native_complete.json',dict(source=0,held=0,qualified=0,blocked='No cross-runtime teacher tape passed original initial state, exact stereo handoff and actual whole-task replay.'));return
        methods={}
        for arm in ARMS:
            baseline=R/'models'/f'{arm}_40000.pt';methods[arm+'_original']=baseline
            dest=F/'models'/f'{arm}_rollin.pt';methods[arm+'_rollin']=dest
            if dest.with_suffix('.json').exists():continue
            m=load(baseline);opt=torch.optim.AdamW(m.return_params(),lr=3e-4,weight_decay=0);ch=sha(baseline)
            for rem in (35,15,5):
                cases=[native_case(c,rem) for c in qualified]
                for i in range(0,len(cases),4):
                    if (R/'drain').exists():raise SystemExit('scoped drain')
                    cs=cases[i:i+4];out=F/'runs/source'/arm;ledger=F/'return'/arm;ledger.mkdir(parents=True,exist_ok=True)
                    mark=ledger/f'r{rem}_g{i}.json';saved=mark.with_suffix('.pt')
                    if mark.exists():
                        ck=torch.load(saved,map_location='cpu',weights_only=False);m.load_state_dict(ck['delta'],strict=False);opt.load_state_dict(ck['opt']);ch=sha(saved);continue
                    miss=[c for c in cs if not (out/(c['id']+'.json')).exists()]
                    if miss:collect(m,miss,engines[:len(miss)],pool,2,'source',out,ch,goals,prefix=open_prefix)
                    tr=[stored(out,c) for c in cs];info=apply(m,tr,opt,normalizer_episodes=4)
                    weights(saved,dict(delta=subset(m),opt=opt.state_dict()));ch=sha(saved)
                    dump(mark,dict(arm=arm,after=ch,actual_group=len(cs),**info))
            weights(dest,dict(state={k:v.cpu() for k,v in m.state_dict().items()},arm=arm,step=40000,seed=11))
            dump(dest.with_suffix('.json'),dict(sha256=sha(dest),parent=sha(baseline),teacher_qualified=len(qualified),native_suffixes=3*len(qualified)))
            del m;torch.cuda.empty_cache()
        lock=dict(models={k:sha(v) for k,v in methods.items()},roster=sha(F/'roster.json'),source_qualification=sha(qualification))
        if (F/'weights_lock.json').exists():assert read(F/'weights_lock.json')==lock
        else:dump(F/'weights_lock.json',lock)
        for method,path in methods.items():
            m=load(path);out=F/'runs/held'/method
            for i in range(0,80,len(engines)):
                if (R/'drain').exists():raise SystemExit('scoped drain')
                cs=[c for c in roster[i:i+len(engines)] if not (out/(c['id']+'.json')).exists()]
                if cs:collect(m,cs,engines[:len(cs)],pool,2,'rollin_held',out,lock['models'][method],goals)
            del m;torch.cuda.empty_cache()
        dump(F/'native_complete.json',dict(source=6*len(qualified),held=320,qualified=len(qualified)))
    finally:
        list(pool.map(lambda s:s.close(),engines));pool.shutdown()
if __name__=='__main__':main()
