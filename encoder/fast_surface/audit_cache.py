"""Check unchanged-weight streaming attention against dense reference states and clock choices."""
import json
from time import perf_counter
import numpy as np
import torch
from cached_teacher import CachedTeacher
from native_anchor import AnchorAssets
from student import DATA,ROOT,digest
from train_student import split,now,save
from score_student import official_windows,assemble,choices,heads
from benchmark import source_clips


@torch.inference_mode()
def audit(assets,parent):
    out={};bank=heads()
    for phase in ('validation','unseen'):
        program,_=official_windows(phase)
        eps=[];values=[];diff=[]
        for row in split()[phase]:
            if row['id'] not in program:continue
            with np.load(DATA/'multichunk/cache/episodes'/row['file']) as f:
                e=dict(**row,z=torch.as_tensor(f['z'].astype('float32'),device='cuda'),q=torch.as_tensor(f['q'],device='cuda'),a=torch.as_tensor(f['a'],device='cuda'))
            with np.load(DATA/'frozen_feats'/row['file']) as f:
                cls=f['cls'];x=torch.as_tensor(np.concatenate([cls,f['grid'].reshape(len(cls),-1)],1).astype('float32'),device='cuda')
            streaming=parent.state(e['task'])
            y=torch.stack([streaming.observe(v) for v in x]);eps.append(e);values.append(y)
            # Original saved reference is quantized to FP16. Compare directly to an FP32 dense recurrence as well.
            ema=x[0];seq=[]
            for v in x:
                ema=assets.alpha*v+(1-assets.alpha)*ema;seq.append((ema-assets.xmean)/assets.xstd)
            xx=torch.stack(seq)[None];tid=e['task'];mask=torch.ones(xx.shape[:2],device='cuda',dtype=torch.bool)
            exact=assets.surface(xx,mask,words=assets.words[tid:tid+1],wmask=assets.wordmask[tid:tid+1])[0]
            diff.append([float(abs(y-exact).max()),float(abs(y-exact).mean()),float(abs(y-e['z']).mean())])
        z,q,a,ids=assemble(eps,program,[e['z'] for e in eps]);yc,_,_,ids2=assemble(eps,program,values)
        if not np.array_equal(ids,ids2):raise ValueError(phase)
        ref=choices(bank,z,q,a);check=choices(bank,yc,q,a)
        delta=np.array(diff);out[phase]=dict(episodes=len(eps),frames=sum(len(e['z']) for e in eps),windows=len(ids),max_abs_against_full_float32=float(delta[:,0].max()),
                                            mean_abs_against_full_float32=float(delta[:,1].mean()),mean_abs_against_saved_float16=float(delta[:,2].mean()),
                                            discordant={m:int((ref[m][0]!=check[m][0]).sum()) for m in bank},
                                            max_logit_error={m:float(abs(ref[m][1]-check[m][1]).max()) for m in bank})
    return out


@torch.inference_mode()
def timed(assets,parent):
    rows,frames=source_clips();out={'dense':[],'incremental':[]}
    for j,(row,ims) in enumerate(zip(rows[:5],frames[:5])):
        methods=['dense','incremental'] if j%2==0 else ['incremental','dense']
        for key in methods:
            st=None;elapsed=[]
            for t,img in enumerate(ims):
                torch.cuda.synchronize();start=perf_counter()
                if t==0:
                    # Charge text-prefix construction once per episode, even for a repeated instruction.
                    if key=='incremental':parent.words.pop(row['task'],None)
                    st=parent.state(row['task']) if key=='incremental' else assets.state(row['task'])
                z=st.observe(assets.vision_batch([img])[0]);torch.cuda.synchronize();elapsed.append((perf_counter()-start)*1000)
            out[key].append(elapsed)
    report={}
    for k,rows in out.items():
        x=np.array(rows);report[k]=dict(ms_per_control=float(x.mean()),p50=float(np.median(x)),p95=float(np.percentile(x,95)),
                                      startup_ms=float(x[:,0].mean()),late_ms=float(x[:,120:].mean()),episode_means=x.mean(1).tolist())
    return report,out


def main():
    if not (ROOT/'native_candidate.json').exists():raise ValueError('Declare the primary native candidate first')
    dest=ROOT/'cache_audit';dest.mkdir(exist_ok=True);a=AnchorAssets();cached=CachedTeacher(a)
    # GPU warmup, all checkpoints identical.
    tid=split()['validation'][0]['task'];s=cached.state(tid);s.observe(a.xmean)
    scores=audit(a,cached);timing,samples=timed(a,cached)
    save(dest/'timings.json',samples);save(dest/'summary.json',dict(utc=now(),precision='Full-float32 teacher surface; frozen DINOv2-B actual image and text weights',reference='Real teacher, all available image features and full current history',parity=scores,timing=timing,
                                                                     source_sha=digest(ROOT/'code/cached_teacher.py')))
    print('cached reference audit',scores,timing,flush=True)


if __name__=='__main__':main()

