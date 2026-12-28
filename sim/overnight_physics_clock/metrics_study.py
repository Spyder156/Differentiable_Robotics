"""Separate computation precision, observation whitening and physical measurement reliability."""
import json,shutil,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.nn import functional as F
from mixer import Mixer

COHORTS=('fp32_whitened','fp32_native','fp32_reliability')
class MetricTurn(Mixer):
    def __init__(self,weights):
        super().__init__('prefix_turn')
        # A nonsingular diagonal map retains every coordinate. The motor-conditioning path is unchanged.
        self.register_buffer('metric_scale',torch.as_tensor(weights,dtype=torch.float32),persistent=False)
    def forward(self,v,qprev,time,goal,plan):
        h,z,_=self.encode(v,qprev,time,goal,plan)
        first=(z[:,-2]-z[:,-3])*self.metric_scale
        second=(z[:,-1]-z[:,-2])*self.metric_scale
        ok=(first.norm(dim=-1)>1e-6)&(second.norm(dim=-1)>1e-6)
        diff=F.normalize(second,dim=-1,eps=1e-6)-F.normalize(first,dim=-1,eps=1e-6)
        turn=.5*diff.norm(dim=-1)*ok
        score=self.offset+F.softplus(self.gain)*(turn-.5)
        return score,turn,self.sequence(h[:,-1]).reshape(-1,2,10,7),h[:,-1],z[:,-1]
def register(root):
    d=dict(cohorts=COHORTS,fit='Use original and pooled newly sampled source physical labels with the same source initialization, native returns, ordered trajectory objective, updates, seeds and source-validation rule as the FP16-storage whitened cohort. Re-encode recorded RGB through the frozen original camera in full FP32. Verify rounding recovers the prior storage for every source frame.',
      geometry='Full 2304-D enriched features in all arms. Whitened uses the existing standardization. Native multiplies the standardized displacement by the original source per-coordinate standard deviation. Reliability scales standardized displacements by the square root of the fraction of original source per-coordinate physical motion energy versus physical plus optical perturbation energy. Regularize the fraction toward a floor of .025 to preserve full rank. Camera, attention trunk and motor input scaling are otherwise held fixed.',
      optical='Use only original training references. Estimate optical nuisance energy by half-pixel bilinear translations of already observed source RGBs. This is an image-plane perturbation, separately from native camera calibration studies. No new held-out pixels enter estimation.',
      new_starts='Use exactly the previously registered 38 clean active-study starts and original released motor. All metric variants make two calls per full twelve controls. Also score on the pre-registered independently executed early/late held-out physical futures. Keep weak and strong results.')
    p=root/'metric_protocol.json'
    if p.exists():assert json.loads(p.read_text())==json.loads(json.dumps(d))
    else:p.write_text(json.dumps(d,indent=2))

def cache(root,group,cases,cam):
    from PIL import Image
    from dataset import read_ref
    src=root/group/'reference';dest=root/'training_cache'/'metric'/('primary' if group=='' else group)
    dest.mkdir(parents=True,exist_ok=True);out={};audit={}
    for c in cases:
        key=c['id'];ref=read_ref(src/(key+'.npz'));base=ref['z'];p=dest/(key+'.npy')
        if p.exists():z=np.load(p,mmap_mode='r')
        else:
            with np.load(src/(key+'.npz')) as f:rgb=f['images']
            z=np.concatenate([cam.encode(rgb[i:i+8]) for i in range(0,len(rgb),8)])
            if z.dtype!=np.float32:raise ValueError(z.dtype)
            tmp=p.with_suffix('.part')
            with tmp.open('wb') as stream:np.save(stream,z)
            tmp.replace(p)
        delta=np.abs(z.astype('f2').astype('f')-base.astype('f'))
        audit[key]=dict(frames=len(z),rounding_max=float(delta.max()),fraction_identical=float(np.mean(delta==0)))
        if audit[key]['fraction_identical']<.99999:raise ValueError((key,audit[key]))
        ref['z']=z;out[key]=ref
    return out,audit

def measure(root,cases,refs,cam,stats):
    from PIL import Image
    dist=np.zeros(2304,'d');motion=np.zeros_like(dist);n=0;steps=0
    for c in cases:
        key=c['id'];z=refs[key]['z'];dz=np.diff(z,axis=0).astype('d')
        motion+=(dz*dz).sum(0);steps+=len(dz)
        with np.load(root/'reference'/(key+'.npz')) as f:rgb=f['images']
        ids=np.unique(np.linspace(3,len(rgb)-2,10,dtype=int));shift=[]
        for j,ix in enumerate(ids):
            dx,dy=((.5,0.),(0.,.5),(-.5,0.),(0.,-.5))[j%4]
            im=Image.fromarray(rgb[ix]);im=im.transform(im.size,Image.Transform.AFFINE,(1,0,dx,0,1,dy),resample=Image.Resampling.BILINEAR)
            arr=np.asarray(im).copy()
            # Fill the exposed sampling border from the actual original pixels.
            arr[:1]=rgb[ix,:1];arr[-1:]=rgb[ix,-1:];arr[:,:1]=rgb[ix,:,:1];arr[:,-1:]=rgb[ix,:,-1:]
            shift.append(arr)
        zz=np.concatenate([cam.encode(shift[i:i+8]) for i in range(0,len(shift),8)])
        noise=(zz-z[ids]).astype('d');dist+=np.square(noise).sum(0);n+=len(ids)
    signal=motion/steps;nuisance=dist/n
    fraction=(signal+1e-12)/(signal+nuisance+1e-12)
    native=stats['zsd']/np.sqrt(np.mean(stats['zsd']**2))
    return dict(fp32_whitened=np.ones(2304,'f'),fp32_native=native.astype('f'),
       fp32_reliability=np.sqrt(.025+.975*fraction).astype('f'),signal=signal,nuisance=nuisance,frames=n)

def main(root):
    from dataset import partition,read_ref,window,forks
    from train import collate,train_one,document
    from active_fit import rows_for
    from records import load_camera
    import hashlib
    torch.set_num_threads(2);torch.set_float32_matmul_precision('highest')
    old=partition(root);protocol=json.loads((root/'active_protocol.json').read_text());lock=json.loads((root/'fit.lock.json').read_text())
    extra={g:[c for c in protocol['cases'] if c['split']==g] for g in ('train','val')}
    cam=load_camera(root);stats=dict(np.load(root/'models/statistics.npz'));observed={};audits={}
    all0=old['train']+old['val']
    for group,roster in [('',all0),('active_source',protocol['cases'])]:
        ref,report=cache(root,group,roster,cam);observed.update(ref);audits[group or 'primary']=report
    weights=measure(root,old['train'],observed,cam,stats);md=root/'metric_fit';md.mkdir(exist_ok=True)
    np.savez(md/'measurement.npz',**weights);document(md/'input_parity.json',audits)
    del cam;torch.cuda.empty_cache()
    data={};scale=None
    for split in ('train','val'):
        raw={c['id']:read_ref(root/'reference'/(c['id']+'.npz')) for c in old[split]}
        original=forks(root,raw,old[split],stats)
        if split=='train':scale=max(.05,float(np.sqrt(np.mean([r['diff']**2 for r in original]))))
        added,_=rows_for(root/'active_source',extra[split],stats,'all')
        data[split]=original+added
        for r in data[split]:r['inputs']=window(observed[r['case']],r['t'],stats)
    fit,val=[collate(data[x]) for x in ('train','val')];y=fit[-1].cpu().numpy();groups=np.asarray([v['case'] for v in data['train']])
    a=SimpleNamespace(**lock['args'])
    for metric in COHORTS:
        folder=md/metric;models=folder/'models';models.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(root/'models/statistics.npz',models/'statistics.npz')
        np.save(models/'metric_scale.npy',weights[metric]);files=[]
        for seed in (11,22,33):
            state=torch.load(root/'models'/f'init_prefix_turn_s{seed}.pt',map_location='cpu',weights_only=True)
            train_one(folder,'prefix_turn',seed,state,fit,val,y,scale,a,groups,model_factory=lambda _:MetricTurn(weights[metric]))
            files.append(models/f'prefix_turn_s{seed}.pt')
        document(folder/'fit.lock.json',dict(seeds=[11,22,33],sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files+[models/'metric_scale.npy']}))
    score(root)
    (root/'metric_fit.complete').write_text('All full-rank physical metrics frozen.\n')

def score(root):
    from records import load_camera
    from credit_score import pack,predict,summarize
    from dataset import window,forks,read_ref
    root=Path(root);md=root/'metric_fit';stats=dict(np.load(root/'models/statistics.npz'))
    c=json.loads((root/'credit_protocol.json').read_text())['cases'];out=root/'credit_test'
    raw={v['id']:read_ref(out/'reference'/(v['id']+'.npz')) for v in c};rows=forks(out,raw,c,stats)
    cam=load_camera(root);ref,audit=cache(root,'credit_test',c,cam);del cam
    for r in rows:r['inputs']=window(ref[r['case']],r['t'],stats)
    x=pack(rows);dy=np.array([r['diff'] for r in rows]);term=np.array([r['terminal'] for r in rows])
    name={v['id']:v['suite']+'/'+str(v['task']) for v in c};group=np.array([name[r['case']] for r in rows])
    results={}
    for metric in COHORTS:
        path=md/metric/'models';margins=[]
        for seed in (11,22,33):
            state=torch.load(path/f'prefix_turn_s{seed}.pt',map_location='cpu',weights_only=True)
            model=MetricTurn(np.load(path/'metric_scale.npy')).eval();model.load_state_dict(state['state'])
            margins.append(predict(model,x)[0]-state['threshold'])
        m=np.mean(margins,axis=0);results[metric]=summarize(m>0,m,dy,term,group)
    (root/'metric_heldout_credit.json').write_text(json.dumps(dict(results=results,parity=audit),indent=2,allow_nan=False))

def deploy(root,socket,shard,shards):
    import hashlib
    from multiprocessing.connection import Client
    from records import Sim,load_camera
    from rollout import Rules,execute
    spec=json.loads((root/'active_protocol.json').read_text());torch.set_num_threads(2);torch.set_float32_matmul_precision('highest')
    cam=load_camera(root);sim=Sim(port=24401+shard,server=str(root/'code/server.py'),log=str(root/f'metric_eval_sim_{shard}.log'))
    try:
        with Client(socket,family='AF_UNIX') as conn:
            for metric in COHORTS:
                folder=root/'metric_fit'/metric;md=folder/'models';lock=json.loads((folder/'fit.lock.json').read_text())
                p=md/'metric_scale.npy';assert hashlib.sha256(p.read_bytes()).hexdigest()==lock['sha256'][p.name]
                scale=np.load(p);rule=Rules(folder,'prefix_turn',model_factory=lambda _:MetricTurn(scale),storage='fp32')
                group='metric_rollout/'+metric;(root/group/'prefix_turn').mkdir(parents=True,exist_ok=True)
                for c in spec['test'][shard::shards]:execute(root,c,'prefix_turn',sim,conn,cam,rule,group=group)
                del rule;torch.cuda.empty_cache()
            conn.send(None)
    finally:sim.close()
    (root/f'metric_eval_{shard}.complete').write_text('All metric comparisons completed.\n')
if __name__=='__main__':
    root=Path(sys.argv[2])
    if sys.argv[1]=='register':register(root)
    elif sys.argv[1]=='fit':main(root)
    else:deploy(root,sys.argv[3],int(sys.argv[4]),int(sys.argv[5]))
