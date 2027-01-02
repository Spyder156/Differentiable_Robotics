"""Isolated batch-one camera, causal timing and 100-command proposal timings, on real source images."""
from pathlib import Path
import time,json
import torch,numpy as np
from fit import R,Bank,ARMS,dump
from engine import load,wait
@torch.inference_mode()
def measure():
    wait(R/'followup/complete.json')
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    bank=Bank(R,only_split='validation')
    sample=[bank.sample(753+i,'geometry_return',1,'validation')[0] for i in range(12)]
    result={}
    for arm in ARMS:
        m=load(R/'models'/f'{arm}_40000.pt');timing={'sense':[],'clock_only':[],'proposal_only':[]}
        items=[]
        for im,q,g,target,pad in sample:
            q=(q-m.qm)/m.qs
            with torch.autocast('cuda',dtype=torch.bfloat16):
                v=m.encode(im);body=m.body(v,q,g)
            items.append((im[:,-1:],q[:,-1],g,body[:,:-1],target[:,5]))
        for i in range(72):
            im,q,g,history,due=items[i%len(items)]
            def measure_call(key,func):
                a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record();value=func();b.record();b.synchronize()
                if i>=12:timing[key].append(a.elapsed_time(b))
                return value
            def sense():
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    cur=m.encode(im);last=m.body(cur,q[:,None],g)
                body=torch.cat((history,last),1)
                return cur[:,0],body,m.states(body) if m.geometric else None,m.states(body,route=True) if m.geometric else None
            v,body,mp,rp=measure_call('sense',sense)
            if m.geometric:
                age=torch.tensor([7.],device='cuda');left=torch.tensor([3.],device='cuda')
                measure_call('clock_only',lambda:m.clock(rp,due,age,left))
            def propose():
                mu=m.mean(body,rp)
                with torch.autocast('cuda',dtype=torch.bfloat16):return m.plan(v,q,g,mp,mu).clamp(-1,1)
            measure_call('proposal_only',propose)
        result[arm]={k:dict(samples=len(v),p50_gpu_ms=float(np.median(v)),p90_gpu_ms=float(np.quantile(v,.9))) for k,v in timing.items() if v}
        del m;torch.cuda.empty_cache()
    dump(R/'profiles/inference_cost.json',dict(hardware=torch.cuda.get_device_name(),source='12 frozen real validation observations',warmup_repetitions=12,
        scope='batch1 CUDA events, native 256px stereo, excludes CPU camera transport, simulator, logging, image host-to-device, Python queue and enrollment. Sense includes temporal route and executor states only in geometry.',arms=result))
if __name__=='__main__':measure()
