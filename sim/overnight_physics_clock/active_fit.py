"""Compare equal-budget source sampling strategies and deploy the locked policies on fresh starts."""
from pathlib import Path
from types import SimpleNamespace
import hashlib,json,shutil,sys
import numpy as np

def rows_for(out,cases,s,kind):
    from dataset import read_ref,forks
    maps={};repindex={}
    for c in cases:
        key=c['id'];ref=read_ref(out/'reference'/(key+'.npz'))
        info=json.loads((out/'selection'/(key+'.json')).read_text())
        field={'active':'active','random':'uniform','all':'chosen'}[kind]
        ref['chosen']=np.asarray(info[field],int);maps[key]=ref
        repindex[key]=set(int(ref['times'][j]) for j in info['repeat'])
    rows=forks(out,maps,cases,s);repeats=[]
    for r in rows:
        if r['t'] not in repindex[r['case']]:continue
        fut=[]
        for e in (0,1):
            with np.load(out/'forks'/f"{r['case']}_at{r['t']}_e{e}_r1.npz") as f:fut.append((float(f['utility']),int(f['success'])))
        diff=fut[1][0]-fut[0][0];flip=fut[1][1]-fut[0][1]
        repeats.append(dict(case=r['case'],t=r['t'],original_delta=r['diff'],other_delta=diff,original_terminal=r['terminal'],other_terminal=flip))
        if kind=='all':r['diff']=(r['diff']+diff)/2
    return rows,repeats
def outcome(rows):
    y=np.array([r['terminal'] for r in rows]);return dict(pairs=len(y),early_better=int((y==1).sum()),late_better=int((y==-1).sum()),ties=int((y==0).sum()))
def train(root):
    import torch
    from train import train_one,collate,document
    from dataset import partition,read_ref,forks
    torch.set_num_threads(2);torch.set_float32_matmul_precision('highest')
    spec=json.loads((root/'active_protocol.json').read_text());locked=json.loads((root/'fit.lock.json').read_text())
    a=SimpleNamespace(batch=locked['args']['batch'],steps=locked['args']['steps'],radius=locked['args']['radius'])
    s=dict(np.load(root/'models/statistics.npz'));old=partition(root);out=root/'active_source'
    base={};new={spl:[c for c in spec['cases'] if c['split']==spl] for spl in ('train','val')}
    for spl in ('train','val'):
        refs={c['id']:read_ref(root/'reference'/(c['id']+'.npz')) for c in old[spl]}
        base[spl]=forks(root,refs,old[spl],s)
    added_val,_=rows_for(out,new['val'],s,'all');val=collate(base['val']+added_val)
    scale=max(.05,float(np.sqrt(np.mean([r['diff']**2 for r in base['train']]))))
    stats={}
    for group in ('random','active','all'):
        folder=root/'active_fit'/group;models=folder/'models';models.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(root/'models/statistics.npz',models/'statistics.npz')
        extra,reps=rows_for(out,new['train'],s,group);rows=base['train']+extra
        stats[group]=dict(new=outcome(extra),total=outcome(rows),repeat=reps)
        batch=collate(rows);y=batch[-1].cpu().numpy();g=np.asarray([r['case'] for r in rows]);files=[]
        for seed in (11,22,33):
            state=torch.load(root/'models'/f'init_prefix_turn_s{seed}.pt',map_location='cpu',weights_only=True)
            for name in ('prefix_turn','prefix_direct'):
                train_one(folder,name,seed,state,batch,val,y,scale,a,g);files.append(models/f'{name}_s{seed}.pt')
        document(folder/'fit.lock.json',dict(seeds=[11,22,33],sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}))
    document(root/'active_sampling_results.json',stats);(root/'active_fit.complete').write_text('Three source cohorts locked.\n')

def score(root):
    import torch
    from credit_score import pack,predict,summarize
    from dataset import read_ref,forks
    from mixer import Mixer
    torch.set_num_threads(2)
    out=root/'credit_test';cases=json.loads((root/'credit_protocol.json').read_text())['cases']
    s=dict(np.load(root/'models/statistics.npz'));refs={c['id']:read_ref(out/'reference'/(c['id']+'.npz')) for c in cases}
    rows=forks(out,refs,cases,s);x=pack(rows);dy=np.array([r['diff'] for r in rows]);term=np.array([r['terminal'] for r in rows])
    names={c['id']:c['suite']+'/'+str(c['task']) for c in cases};groups=np.array([names[r['case']] for r in rows])
    result={}
    for cohort in ('original','random','active','all'):
        md=(root if cohort=='original' else root/'active_fit'/cohort)/'models'
        for name in ('prefix_turn','prefix_direct'):
            scores=[]
            for seed in (11,22,33):
                d=torch.load(md/f'{name}_s{seed}.pt',map_location='cpu',weights_only=True);net=Mixer(name).eval();net.load_state_dict(d['state'])
                scores.append(predict(net,x)[0]-d['threshold'])
            m=np.mean(scores,axis=0);result[cohort+'_'+name]=summarize(m>0,m,dy,term,groups)
    (root/'active_heldout_credit.json').write_text(json.dumps(result,indent=2,allow_nan=False))
def deploy(root,sock,shard,shards):
    import torch
    from multiprocessing.connection import Client
    from records import Sim,load_camera
    from rollout import Rules,execute
    spec=json.loads((root/'active_protocol.json').read_text());torch.set_num_threads(2);torch.set_float32_matmul_precision('highest');cam=load_camera(root)
    sim=Sim(port=24230+shard,server=str(root/'code/server.py'),log=str(root/f'active_eval_sim_{shard}.log'))
    try:
        with Client(sock,family='AF_UNIX') as conn:
            for cohort,mode in spec['policies']:
                path=root if cohort=='original' else root/'active_fit'/cohort
                rule=Rules(path,mode);group=f'active_rollout/{cohort}';(root/group/mode).mkdir(parents=True,exist_ok=True)
                for c in spec['test'][shard::shards]:execute(root,c,mode,sim,conn,cam,rule,group=group)
                del rule;torch.cuda.empty_cache()
            conn.send(None)
    finally:sim.close()
    (root/f'active_eval_{shard}.complete').write_text('Fresh native starts complete.\n')
if __name__=='__main__':
    root=Path(sys.argv[2])
    if sys.argv[1]=='train':train(root);score(root)
    else:deploy(root,sys.argv[3],int(sys.argv[4]),int(sys.argv[5]))
