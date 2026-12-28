"""Prospectively choose training interventions by the change in the actual proposed control sequence."""
import json,sys
from pathlib import Path
import numpy as np

def register(root):
    old=json.loads((root/'protocol.json').read_text())
    rows=[]
    for split,starts in [('train',(6,34)),('val',(12,40))]:
        first={c['id'].split('_i')[0]+'_'+c['condition']:c for c in old['cases'] if c['split']==split}
        for init in starts:
            for c in first.values():
                rows.append(dict(c,init=init,id=f"{c['suite']}_t{c['task']:02}_i{init:02}_{c['condition']}"))
    assert len(rows)==64
    goal=json.loads((root/'replication_protocol.json').read_text())['cases']
    unique={(c['suite'],c['task']):c for c in goal}
    unique.update({(c['suite'],c['task']):c for c in old['cases'] if c['suite']=='10' and c['split']=='test'})
    test=[dict(c,init=j,split='new_test',id=f"{s}_t{k:02}_i{j:02}_clean") for (s,k),c in unique.items()
          for j in ((7,30,48) if s=='goal' else (7,30))]
    assert len(test)==38
    for c in test:assert not any((x['suite'],x['task'],x['init'])==(c['suite'],c['task'],c['init']) for x in old['cases']+goal)
    spec=dict(cases=rows,test=test,policies=[['original','prefix_turn'],['random','prefix_turn'],['active','prefix_turn'],
        ['all','prefix_turn'],['all','prefix_direct'],['original','fixed6']],
        design='Collect completely new source and validation starts. For each fixed6 reference, split eligible phase-2 opportunities into three equal chronological strata. Sample one uniformly per stratum and separately select the maximum standardized RMS difference between the hypothetical new 8-command future and the remaining 8 commands in the already issued plan. Uniform sampling permits overlap. Standardization is fitted on original train controls. No actual outcome, object coordinates or future image participates in scoring. Remaining trajectory length is used only for the same predeclared eligibility margin as the original forks.',
        replication='Repeat the first uniform and active decision in each reference under a second independent future motor-noise stream. Keep observed prefix, historical motor plans and future noise alignment between the alternatives fixed. Report repeated-label agreement. Primary time-selection comparison uses original common-noise labels. The pooled cohort averages repeated return labels where available.',
        fit='Compare three augmented cohorts using the same locked source-pretrained initial representations, source normalization, 240 optimization steps, three seeds and independent source-validation protocol. Random and active add equal numbers of labels to the same 208 base pairs. All uses their union. Shared complete validation pairs for all groups. Original locked primary models and outcomes remain independently reported.',
        testplan='Score all augmented policies on the same prospectively locked new-task credit panel. Also execute six policies on 38 new physical starts from 14 held-out instructions. No native results from the new starts are used for training or selection.')
    f=root/'active_protocol.json'
    if f.exists():assert json.loads(f.read_text())==spec
    else:f.write_text(json.dumps(spec,indent=2))
def scan(out,c,sim,conn,sdev):
    from records import read,external,Sim,plan,seed_at,dump
    path=out/'selection'/(c['id']+'.json')
    if path.exists():return json.loads(path.read_text())
    ref=read(out/'reference'/(c['id']+'.npz'));times=np.asarray(ref['times'])
    candidates=np.flatnonzero(times+10<len(ref['action']))
    if not len(candidates):raise ValueError('No eligible pair')
    obs=sim.fresh_reset(c['suite'],c['task'],c['init'])
    assert sim.fingerprint()==str(ref['fingerprint'])
    lookup={int(times[i]):int(i) for i in candidates};scores={}
    for t in range(max(lookup)+1):
        external(c,sim,t)
        if t in lookup:
            ix=lookup[t];assert sim.fingerprint()==str(ref['states'][ix])
            j=int(np.searchsorted(ref['cuts'],t-2,side='right'))-1
            new=plan(conn,obs,c,j+1)['plan'][:8];held=ref['plans'][j,2:10]
            scores[ix]=float(np.sqrt(np.mean(((new-held)/sdev)**2)))
        if t<max(lookup):obs.update(sim.step(ref['action'][t]))
    rng=np.random.default_rng(seed_at(c,0,'stratified-source-selection'))
    uniform=[];active=[]
    for block in np.array_split(candidates,min(3,len(candidates))):
        uniform.append(int(rng.choice(block)));active.append(int(max(block,key=lambda i:scores[int(i)])))
    chosen=sorted(set(uniform+active));repeat=sorted({uniform[0],active[0]})
    d=dict(id=c['id'],ticks=times.tolist(),rms={str(k):v for k,v in scores.items()},
        uniform=uniform,active=active,chosen=chosen,repeat=repeat)
    dump(path,d);return d

def collect(root,socket,shard,shards):
    import torch
    from multiprocessing.connection import Client
    from records import Sim,reference,fork,load_camera
    out=root/'active_source'
    for g in ('reference','selection','forks'):(out/g).mkdir(parents=True,exist_ok=True)
    cases=json.loads((root/'active_protocol.json').read_text())['cases'][shard::shards]
    with np.load(root/'models/statistics.npz') as z:sd=z['usd']
    cam=load_camera(root);torch.set_num_threads(2)
    sim=Sim(port=24110+shard,server=str(root/'code/server.py'),log=str(root/f'active_sim_{shard}.log'))
    try:
        with Client(socket,family='AF_UNIX') as conn:
            for c in cases:
                reference(out,c,sim,conn,cam)
                choice=scan(out,c,sim,conn,sd)
                fork(out,c,sim,conn,cam,selected=choice['chosen']);fork(out,c,sim,conn,cam,selected=choice['repeat'],repeat=1)
            conn.send(None)
    finally:sim.close()
    (root/f'active_{shard}.complete').write_text('Both source sampling strategies and repeats complete.\n')
if __name__=='__main__':
    if sys.argv[1]=='register':register(Path(sys.argv[2]))
    else:collect(Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]),int(sys.argv[5]))
