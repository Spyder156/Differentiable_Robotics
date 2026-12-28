"""Camera-only readouts of verified native motor forks, using records from the historical physical assay."""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from camera import Captured, Tail, load_camera, sha, shift, write
from study import Data, distance

HORIZONS=(4,8)
def rows(root):
    out=[]
    for folder,phase in [('counterfactual','source'),('precision_physical','test')]:
        base=root/'branch_rgb'/folder
        for r in json.loads((base/'protocol.json').read_text())['rows']:
            if phase=='source' and r['split'] not in ('train','validation'):continue
            path=base/'scenes'/(r['key']+'.npz')
            out.append(dict(**{k:v for k,v in r.items() if k!='split'},part=r['split'] if phase=='source' else phase,
                            path=str(path),source_sha=sha(path)))
    return out

def delta_q(q):
    return np.concatenate([q[...,:3],(q[...,6:7]-q[...,7:8])],axis=-1)*1000

@torch.inference_mode()
def capture(root,roster,cache):
    marker=root/'physical/branch_source.json'
    if marker.exists() and cache.exists():return
    net=load_camera(root);tail=Tail(net);capt=[]
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None];sd=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    def stop(mod,args):capt.append(args[0].half());raise Captured()
    hook=tail.block.register_forward_pre_hook(stop);mem=np.lib.format.open_memmap(cache,mode='w+',dtype='float16',shape=(len(roster),2,15,257,768))
    qdelta=[];finger=[];acts=None
    for i,r in enumerate(roster):
        with np.load(r['path']) as d:
            native=d['rgb'];q=d['q'][:,[3,7],:];z=d['history'][-1];q0=d['history_q'][-1];code=d['actions']
            assert np.unique(code,axis=0).shape==(7,7)
            if acts is None:acts=code.copy()
            assert np.array_equal(acts,code)
            native=native[:,[3,7]] if native.shape[1]==8 else native
            assert native.shape==(7,2,224,224,3)
            physical=native.transpose(1,0,2,3,4).reshape(14,224,224,3)
            frames=np.concatenate([z[None],physical]);qdelta.append((delta_q(q)-delta_q(q0)).transpose(1,0,2))
            finger.append(str(d['fork'] if 'fork' in d else d['fork_fingerprint']))
        shift_rgb=[]
        for j,f in enumerate(frames):
            at=0 if j==0 else 4 if j<=7 else 8
            b=hashlib.sha256(f"forced-physical/{r['key']}/{at}".encode()).digest()[0]
            shift_rgb.append(shift(f,*[(-1,0),(1,0),(0,1),(0,-1)][b%4]))
        both=np.stack([frames,np.stack(shift_rgb)]).reshape(-1,224,224,3);values=[]
        for offset in range(0,len(both),8):
            chunk=both[offset:offset+8];n=len(chunk)
            if n<8:chunk=np.concatenate([chunk,np.repeat(chunk[-1:],8-n,axis=0)])
            x=torch.tensor(chunk,device='cuda').permute(0,3,1,2).float()/255
            try:
                with torch.autocast('cuda',dtype=torch.bfloat16):net((x-mean)/sd)
                raise RuntimeError('Last block not captured')
            except Captured:values.append(capt.pop()[:n])
        mem[i]=torch.cat(values).reshape(2,15,257,768).cpu().numpy()
    hook.remove();mem.flush();del mem
    np.savez_compressed(root/'physical/actual_native.npz',delta=np.stack(qdelta),fork=np.array(finger),actions=acts)
    write(marker,dict(roster=roster,protocol=sha(root/'code/BRANCH_PROTOCOL.md'),motor_receipt=sha(root/'physical/actual_native.npz'),
                      source=int(sum(r['part']=='train' for r in roster)),validation=int(sum(r['part']=='validation' for r in roster)),test=int(sum(r['part']=='test' for r in roster))))

def fit(x,y,lam):
    x=x.reshape(-1,x.shape[-1]);y=y.reshape(-1,y.shape[-1]);mu=x.mean(0);sd=x.std(0).clamp_min(.0001);xx=(x-mu)/sd
    ym=y.mean(0);coef=torch.linalg.solve(xx.T@xx+(lam*len(xx))*torch.eye(xx.shape[-1],device='cuda'),xx.T@(y-ym))
    return dict(mu=mu,sd=sd,ym=ym,coef=coef)
def apply(x,b):return ((x-b['mu'])/b['sd'])@b['coef']+b['ym']

@torch.inference_mode()
def encode(root,ds,tag,lock,roster,h,projection):
    folder=root/'physical';fname=folder/(tag+'_features.npz')
    if fname.exists():return
    p=root/'models'/(tag+'.pt');assert sha(p)==lock['fixed_sha'];ck=torch.load(p,weights_only=True,map_location='cuda')
    tail=Tail(load_camera(root)).eval()
    if ck['camera']:tail.load_state_dict(ck['camera'])
    feats=[];obs=[]
    for i in range(0,len(h),4):
        z=tail(torch.tensor(np.array(h[i:i+4]),device='cuda')).float();v=(z-ds.vmu)/ds.vsd
        base=v[:,:,:1]@projection;end=(v[:,:,1:]@projection).reshape(len(z),2,2,7,-1);base=base[:,:,:,None].expand_as(end)
        feats.append(torch.cat([end-base,base],-1).half().cpu().numpy())
        dims=[]
        for rep in (v,z):
            ends=rep[:,:,1:].reshape(len(z),2,2,7,-1);raw=ends[:,0];ref=raw[:,:,:1]
            step=distance(raw-ref).sqrt();jitter=distance(ends[:,0]-ends[:,1]).sqrt()
            dims.append(torch.stack([step[:,:,1],step[:,:,2:].mean(2),jitter.mean(2)],-1).cpu().numpy())
        obs.append(np.stack(dims,1))
    np.savez_compressed(fname,x=np.concatenate(feats),rms=np.concatenate(obs))

def srcfit(root,tag,roster):
    p=root/'physical';sealed=p/(tag+'_readout.json')
    if sealed.exists():return
    with np.load(p/(tag+'_features.npz')) as f:x=torch.tensor(f['x'],device='cuda').float()
    q=torch.tensor(np.load(p/'actual_native.npz')['delta'],device='cuda').float();cls=torch.eye(7,device='cuda')[None,None].expand(len(q),2,-1,-1)
    target=torch.cat([cls,q],-1);idx=np.array([r['part']=='train' for r in roster]);val=np.array([r['part']=='validation' for r in roster])
    heads=[];selections=[]
    for t in range(2):
        candidates=[]
        for lam in (.003,.03,.3):
            b=fit(x[idx,0,t],target[idx,t],lam);est=apply(x[val,0,t],b)
            acc=(est[...,:7].argmax(-1)==cls[val,t].argmax(-1)).float().mean().item()
            candidates.append((acc,lam,b))
        k=max(range(len(candidates)),key=lambda a:candidates[a][0]);heads.append({k:v.cpu() for k,v in candidates[k][2].items()});selections.append(dict(lambda_chosen=candidates[k][1],validation=[list(a[:2]) for a in candidates]))
    out=p/(tag+'_inverse.pt');torch.save(heads,out);write(sealed,dict(selections=selections,weight=sha(out),features=sha(p/(tag+'_features.npz'))))

def test(root,tag,roster):
    folder=root/'physical';info=json.loads((folder/(tag+'_readout.json')).read_text());assert sha(folder/(tag+'_inverse.pt'))==info['weight']
    heads=torch.load(folder/(tag+'_inverse.pt'),map_location='cuda',weights_only=True)
    with np.load(folder/(tag+'_features.npz')) as f:x=torch.tensor(f['x'],device='cuda').float();rms=f['rms']
    q=np.load(folder/'actual_native.npz')['delta'];inds=[i for i,r in enumerate(roster) if r['part']=='test'];records=[]
    for t in range(2):
        for o,view in enumerate(('clean','shift')):
            pred=apply(x[inds,o,t],heads[t]).cpu().numpy()
            for j,i in enumerate(inds):
                v=rms[i,0,t];native=rms[i,1,t];gt=q[i,t];est=pred[j,:,7:];choice=pred[j,:,:7].argmax(-1);effect=gt[1:]-gt[0]
                records.append(dict(key=roster[i]['key'],suite=roster[i]['suite'],task=roster[i]['task'],init=roster[i]['init'],
                    horizon=HORIZONS[t],view=view,choices=choice.tolist(),truth=list(range(7)),action_accuracy=float((choice==np.arange(7)).mean()),
                    xx_yy_zz_jaw_mm=est.tolist(),truth_delta_mm=gt.tolist(),eef_mm=float(np.linalg.norm(est[:,:3]-gt[:,:3],axis=1).mean()),jaw_mm=float(np.abs(est[:,3]-gt[:,3]).mean()),
                    effect_arm_mm=float(np.linalg.norm(effect[1:,:3],axis=1).mean()),effect_jaw_mm=float(abs(effect[0,3])),jaw_rms=float(v[0]),arm_rms=float(v[1]),optical=float(v[2]),
                    jaw_ratio=float(v[0]/v[2]),arm_ratio=float(v[1]/v[2]),native_jaw=float(native[0]),native_arm=float(native[1]),native_optical=float(native[2])))
    write(folder/(tag+'_test.json'),dict(rows=records,readout=info['weight'],readout_lock=sha(folder/'readout_lock.json')))

def main(root):
    folder=root/'physical';folder.mkdir(exist_ok=True)
    while not (root/'branch.ready').exists() or not (root/'retention.ready').exists():time.sleep(3)
    roster=rows(root);hroot=Path('/tmp/continuity-camera-hidden/branch.npy');capture(root,roster,hroot)
    h=np.load(hroot,mmap_mode='r');ds=Data(root);gen=torch.Generator(device='cuda').manual_seed(8855)
    projection=torch.randn(2304,256,device='cuda',generator=gen)/2304**.5
    arms={}
    for path in sorted(root.glob('*_fit_lock.json')):arms.update(json.loads(path.read_text())['arms'])
    for tag,info in arms.items():
        encode(root,ds,tag,info,roster,h,projection);srcfit(root,tag,roster);print('Fit',tag,flush=True)
    write(folder/'readout_lock.json',dict(cameras={k:v['fixed_sha'] for k,v in arms.items()},readouts={k:sha(folder/(k+'_readout.json')) for k in arms},source=sha(folder/'branch_source.json'),code=sha(Path(__file__)),time=time.time()))
    for tag in arms:test(root,tag,roster)
    write(folder/'complete.json',dict(test={k:sha(folder/(k+'_test.json')) for k in arms},seconds=time.time()));print('Completed branches',len(roster),len(arms),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();torch.set_num_threads(1);main(a.root)
