"""Lock identical motor/identity probes on source data, then score the task-withheld paths."""
import argparse
import json
import numpy as np
import torch
from camera import DATA,ROOT,digest
from train_views import now,save_json
from readouts import fit_pca,reduce_data,fit_motor,fit_identity,MotorProbe,identity_x,predict,words
from evaluate import identity_readout,aggregate
from representation import measures
from pooled_rank import spectrum

TWIN=DATA/'grasp_branch/identity'


class IdentityMap:
    name='camera'
    def encode(self,x,inertia=None):return x.cuda().float()


def episodes(index,rows,phase):
    out=[]
    for row in rows:
        with np.load(ROOT/'encoded'/phase/row['file']) as f:
            y=torch.from_numpy(f['z'][index].copy())
            extra={}
            if phase=='unseen':extra=dict(noisy=f['noisy'][index].copy(),t=f['t'].copy(),xy=f['xy'].copy())
        with np.load(DATA/'multichunk/cache/episodes'/row['file']) as f:
            action=f['a'] if 'a' in f else f['actions']
            a=torch.as_tensor(action,device='cuda',dtype=torch.float32)
        if len(y)!=len(a):raise ValueError(row['id'])
        out.append(dict(**row,raw=y,inertia=None,a=a,**extra))
    return out


def twins(index,phase):
    rows=[json.loads(line) for line in (TWIN/f'{phase}.jsonl').read_text().splitlines()]
    grouped={}
    for row in rows:grouped.setdefault(row['path'],[]).append(row)
    entries=[]
    for path,rr in sorted(grouped.items()):
        uid=path.split('/')[-1].split('.')[0]
        if phase=='test':truth=json.loads((TWIN/'native'/f'{uid}.json').read_text())['success'][0]
        else:truth=[next(row['continue_success'] for row in rr if color in row['instruction']) for color in ('white','red')]
        if sum(truth)!=1:continue
        with np.load(ROOT/'twin'/phase/f'{uid}.npz') as f:x=torch.from_numpy(f['z'][index].copy())
        entries.append(dict(id=uid,target=int(truth[0]),raw=x,inertia=None))
    return entries


def calibrate():
    (ROOT/'probes').mkdir(exist_ok=True);names=json.loads((ROOT/'methods.json').read_text())
    split=json.loads((DATA/'multichunk/cache/manifest.json').read_text())['splits']
    lang=words();tools=IdentityMap();lock={}
    with np.load(DATA/'tokenizer5/tok7_lang_fixed10/norm.npz') as f:
        am=torch.as_tensor(f['a_mean'],device='cuda');sd=torch.as_tensor(f['a_std'],device='cuda')
    for i,name in enumerate(names):
        dest=ROOT/'probes'/f'{name}.pt'
        if not dest.exists():
            data=episodes(i,split['train'],'train');val=episodes(i,split['validation'],'validation')
            pc=fit_pca(tools,data);tr=reduce_data(tools,data,pc);va=reduce_data(tools,val,pc)
            value,step,net=fit_motor(tr,va,lang,am,sd)
            ident=fit_identity(tools,twins(i,'train'),twins(i,'validation'))
            tmp=dest.with_suffix('.part')
            torch.save(dict(pca={k:v.cpu() for k,v in pc.items()},model=net,identity=ident,selected=step,validation_mae=value,am=am.cpu(),sd=sd.cpu()),tmp)
            tmp.replace(dest)
            del data,val,tr,va
        lock[name]=digest(dest);print('readout frozen',name,flush=True)
    save_json(ROOT/'probe_freeze.json',dict(utc=now(),encoders=digest(ROOT/'freeze.json'),probes=lock,
              motor_train=len(split['train']),motor_val=len(split['validation']),motor_inputs='64 source PCA components plus instruction',
              identity='goal-free final four mean and change vs first four; 120 train, 32 validation, existing matched color-swap pairs'))


def evaluate():
    rw=json.loads((ROOT/'probe_freeze.json').read_text());names=json.loads((ROOT/'methods.json').read_text());split=json.loads((DATA/'multichunk/cache/manifest.json').read_text())['splits']
    lang=words();src=IdentityMap();(ROOT/'results').mkdir(exist_ok=True);allreports={}
    for index,name in enumerate(names):
        file=ROOT/'results'/f'{name}.json'
        if file.exists():allreports[name]=json.loads(file.read_text());continue
        path=ROOT/'probes'/f'{name}.pt'
        if digest(path)!=rw['probes'][name]:raise ValueError(name)
        ck=torch.load(path,map_location='cpu',weights_only=True)
        test=episodes(index,split['unseen'],'unseen');pc={k:v.cuda() for k,v in ck['pca'].items()}
        model=MotorProbe().cuda().eval();model.load_state_dict(ck['model'])
        rows=predict(model,reduce_data(src,test,pc),lang,ck['am'].cuda(),ck['sd'].cuda())
        pooled=[]
        for r,e in zip(rows,test):
            y=e['raw'].float().numpy();geom=measures(y);delta=np.diff(y,axis=0)
            norm=max(np.sqrt(np.square(np.linalg.norm(delta,axis=1)).mean()),1e-8)
            shift=np.linalg.norm(y[e['t']]-e['noisy'].astype('float32'),axis=1)/norm
            magnitude=abs(e['xy']).max(1);r.update(geometry=geom,jitter_to_motion_1px=float(np.median(shift[magnitude==1])),jitter_to_motion_2px=float(np.median(shift[magnitude==2])))
            pooled.append(y[np.linspace(0,len(y)-1,6,dtype=int)])
        arr=np.stack(pooled);w=(arr-arr.mean(1,keepdims=True)).reshape(-1,192);u=arr.reshape(-1,192)
        twin=twins(index,'test')
        report=dict(episodes=rows,identity=identity_readout(identity_x(src,twin),twin,ck['identity']),pooled=dict(all=spectrum(u-u.mean(0)),episode_centered=spectrum(w)),
                    probe_val_mae=ck['validation_mae'],probe_selected_step=ck['selected'])
        save_json(file,report);allreports[name]=report;print('scored held out',name,flush=True)
    table={};by={}
    for key in ('original192','single','synchronized','shuffled'):
        reps=[allreports[key]] if key=='original192' else [allreports[f'{key}_s{s}'] for s in (11,22,33)]
        table[key],by[key]=aggregate(reps)
    for name in ('raw_dino','inertia_v1c'):
        doc=json.loads((DATA/'inertia_relations/results'/f'{name}.json').read_text())
        table[name],by[name]=aggregate([doc])
    intervals={};rng=np.random.default_rng(5221)
    for n,stats in by.items():
        if n=='synchronized':continue
        deltas={}
        for metric in stats:
            d=by['synchronized'][metric]-stats[metric];rep=d[rng.integers(len(d),size=(10000,len(d)))].mean(1)
            deltas[metric]=dict(task_macro=float(d.mean()),cluster95=np.percentile(rep,[2.5,97.5]).tolist())
        intervals[n]=deltas
    save_json(ROOT/'results/summary.json',dict(encoders=rw['encoders'],table=table,synchronized_minus=intervals))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['fit','evaluate']);args=p.parse_args()
    torch.set_float32_matmul_precision('high')
    if args.mode=='fit':calibrate()
    else:evaluate()

