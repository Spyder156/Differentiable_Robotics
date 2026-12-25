"""Measure true serial camera latency and eight-stream feature throughput on source episodes."""
import io
import json
import subprocess
from time import perf_counter
import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import torch
from student import DATA,ROOT,Stream,resize,digest
from train_student import language,split,save,now
from score_student import load_model,STRIDES
from sparse import SparseStream
from native_anchor import AnchorAssets


def source_clips():
    selected=[];scenes=[]
    for row in split()['validation']:
        path=DATA/'data/libero_full/data'/f"chunk-{row['id']//1000:03}"/f"episode_{row['id']:06}.parquet"
        table=pq.read_table(path,columns=['image'])
        if len(table)<160 or row['task'] in {x['task'] for x in selected}:continue
        ims=[]
        for obj in table['image'].slice(0,160).to_pylist():
            with Image.open(io.BytesIO(obj['bytes'])) as f:ims.append(np.array(f.convert('RGB')))
        selected.append(row);scenes.append(ims)
        if len(selected)==8:break
    if len(selected)!=8:raise ValueError('Insufficient disjoint-task source timing scenes')
    return selected,np.asarray(scenes)


@torch.inference_mode()
def serial(assets,nets,lang,rows,frames):
    names=['teacher']+list(nets)+[f'sparse{s}' for s in STRIDES]
    measures={n:[] for n in names};samples={n:[] for n in names};order=np.random.default_rng(35356)
    for i,(row,images) in enumerate(zip(rows,frames)):
        if i>=5:break
        task=row['task']
        for k in order.permutation(len(names)):
            name=names[k];s=None
            if name=='teacher' or name.startswith('sparse'):
                stride=1 if name=='teacher' else int(name[6:]);s=SparseStream(assets,task,stride)
            else:s=Stream(nets[name])
            values=[]
            for j,img in enumerate(images):
                torch.cuda.synchronize();t=perf_counter()
                if name in nets and j==0:
                    z0=assets.state(task).observe(assets.vision_batch([img])[0]) if name=='start_anchor_s11' else None
                    s.reset(lang[task],z0)
                z=s.observe(img);torch.cuda.synchronize();values.append(1000*(perf_counter()-t))
                if j in (0,9,63,159):samples[name].append(z.detach().float().cpu().numpy())
            measures[name].append(values)
        print('timed full matched 160-frame serial histories',i+1,flush=True)
    out={}
    for n,seq in measures.items():
        v=np.asarray(seq)
        out[n]=dict(ms_per_control=float(v.mean()),fps=float(1000/v.mean()),p50=float(np.median(v)),p95=float(np.percentile(v,95)),p99=float(np.percentile(v,99)),
                    startup_ms=float(v[:,0].mean()),steady_ms=float(v[:,1:].mean()),early_1_40_ms=float(v[:,:40].mean()),late_121_160_ms=float(v[:,120:].mean()),
                    per_episode_ms=v.mean(1).tolist())
    return out,measures


@torch.inference_mode()
def batch8(assets,nets,lang,rows,frames):
    tasks=[r['task'] for r in rows];n=len(rows);results={};ids=torch.as_tensor(tasks,device='cuda')
    for name in ['teacher','semantic_motion_s11','frame_s11','start_anchor_s11','sparse8','sparse16','sparse32']:
        history=[];zs=None;ema=None;raw=None;one=None;net=nets.get(name);stride=1 if name=='teacher' else int(name[6:]) if name.startswith('sparse') else None
        torch.cuda.synchronize();begin=perf_counter()
        for t in range(160):
            images=frames[:,t]
            if net is None:
                if t%stride==0:raw=assets.vision_batch(images)
                ema=raw if ema is None else assets.alpha*raw+(1-assets.alpha)*ema
                history.append((ema-assets.xmean)/assets.xstd)
                if t%stride==0:
                    x=torch.stack(history,dim=1);mask=torch.ones(x.shape[:2],dtype=torch.bool,device='cuda')
                    zs=assets.surface(x,mask,words=assets.words[ids],wmask=assets.wordmask[ids])[:,-1]
            else:
                if t==0:
                    goal=net.goal(lang[ids]);one=net.mean[None].expand(n,-1)
                    if name=='start_anchor_s11':
                        first=assets.vision_batch(images);x=((first-assets.xmean)/assets.xstd)[:,None]
                        m=torch.ones((n,1),device='cuda',dtype=torch.bool);one=assets.surface(x,m,words=assets.words[ids],wmask=assets.wordmask[ids])[:,0]
                pixels=torch.as_tensor(np.stack([resize(im) for im in images]),device='cuda')[:,None]
                history=(history+[net.visual(pixels)])[-17:];ticks=torch.arange(t+1-len(history),t+1,device='cuda')[None].expand(n,-1)
                out,_=net.mix_observations(torch.cat(history,1),goal,ticks,one,last_only=True);zs=out[:,-1]*net.std+net.mean
        torch.cuda.synchronize();elapsed=perf_counter()-begin
        results[name]=dict(batch_size=n,frames=n*160,seconds=elapsed,camera_states_per_second=n*160/elapsed)
    return results


def main():
    folder=ROOT/'timing';folder.mkdir(exist_ok=True);freeze=json.loads((ROOT/'freeze.json').read_text());assets=AnchorAssets()
    rows,frames=source_clips();lang=language();nets={f'{n}_s11':load_model(f'{n}_s11',freeze) for n in ['semantic_motion','frame','start_anchor','language_clock']}
    # Warm every kernel family and exclude model loading from each episode's first frame.
    ref=assets.state(rows[0]['task']);z=ref.observe(assets.vision_batch([frames[0,0]])[0])
    for name,net in nets.items():
        fast=Stream(net);fast.reset(lang[rows[0]['task']],z)
        for img in frames[0,:24]:fast.observe(img)
    hw=torch.cuda.get_device_properties(0)
    utilization=lambda:subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader']).decode().strip()
    before=utilization();start=now();serial_stats,raw=serial(assets,nets,lang,rows,frames);batched=batch8(assets,nets,lang,rows,frames)
    ranks={}
    for name in nets:
        target=serial_stats[name]['ms_per_control']
        ranks[name]=min(STRIDES,key=lambda s:abs(np.log(serial_stats[f'sparse{s}']['ms_per_control']/target)))
    save(folder/'observations.json',raw)
    save(folder/'summary.json',dict(utc_begin=start,utc_end=now(),device=hw.name,source_episode_ids=[r['id'] for r in rows],
                                    runtime='External 256x256 uint8 images already in host RAM, GPU-synchronized per control, actual PIL preprocessing, transfer, causal feature model and streaming state. Frozen instruction tokens available at reset. Excludes simulator, pi0.5 generator and scheduler. Model weights resident. All methods share the same GPU with other authorized studies.',
                                    serial=serial_stats,vectorized=batched,nearest_rate_sparse_stride=ranks,background_gpu_before=before,after=utilization(),
                                    observations_sha256=digest(folder/'observations.json')))
    print('GPU camera cost ms', {n:round(v['ms_per_control'],3) for n,v in serial_stats.items()},flush=True)


if __name__=='__main__':main()

