"""Count exercised parameters and measured native operator FLOPs on a real demonstration slice."""
import io,json,sys,time
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
import torch
from contact_extract import read_packet,write_packet
from model import PixelActor,PixelPolicy,HISTORY
from intact import IntactActor,IntactPolicy
from bridge import BridgeActor,BridgePolicy
from objective import objective
from bank import LANG
from pixels import DESIGN,location


class Slice:
    def __init__(self,side,batch):
        row=json.loads(DESIGN.read_text())['splits']['train'][0];self.row=row;t=pq.read_table(location(row),columns=['image','wrist_image','state','actions']).to_pydict();self.frames=[]
        for imgs in zip(t['image'][:51],t['wrist_image'][:51]):
            self.frames.append([np.array(Image.open(io.BytesIO(s['bytes'])).convert('RGB'))for s in imgs]);
        self.pictures=np.asarray([[np.asarray(Image.fromarray(im).resize((side,side),Image.Resampling.BICUBIC))for im in pair]for pair in self.frames]);q=np.array(t['state'],'f');a=np.array(t['actions'],'f');self.q=q[:51];self.prev=np.r_[a[:1]*0,a[:-1]][:51]
        with np.load(LANG)as z:self.lang=((z['tokens']*z['mask'][...,None]).sum(1)/z['mask'].sum(1)[:,None]).astype('f')[row['task']]
        # Repeat the same genuine slice solely to audit the optimizer's actual batch shapes and memory.
        dev=lambda x:torch.from_numpy(np.asarray(x)).cuda()[None].expand(batch,*x.shape);idx=np.clip(11+np.arange(40)[:,None]+np.arange(20)[None],0,len(a)-1)
        self.input=(dev(self.pictures[:,0]),dev(self.pictures[:,1]),dev(self.q),dev(self.prev),dev(self.lang));self.y=dev(a[idx]);self.batch_size=batch
    def batch(self,unused):return self.input,self.y


def profile(cfg):
    blob=read_packet();mode=cfg['mode'];family=cfg.get('family','intact' if cfg.get('full') else 'compact')
    actor_type,policy_type,side,batch={'intact':(IntactActor,IntactPolicy,112,2),'compact':(PixelActor,PixelPolicy,56,16),'bridge':(BridgeActor,BridgePolicy,112,2)}[family]
    ck=torch.load(io.BytesIO(blob),map_location='cpu',weights_only=True);del blob
    with torch.device('meta'):
        m=actor_type(mode)
    m.load_state_dict(ck['state'],assign=True);del ck;m.cuda().train();bank=Slice(side,batch);t=[]
    def run():
        m.zero_grad(set_to_none=True);loss,_=objective(m,bank,None);loss.backward()
    for _ in range(4):
        torch.cuda.synchronize();s=time.perf_counter();run();torch.cuda.synchronize();t.append(time.perf_counter()-s)
    active={};total={}
    for n,p in m.named_parameters():
        g='image' if n.startswith('camera.')else 'plan_and_gate'if n.startswith(('plan.','path.','direction.'))or n=='offset'else 'ordered_motor'if n.startswith(('motor.','conv_'))or n=='queries'else 'temporal_and_sensor_mixer'
        total[g]=total.get(g,0)+p.numel();active[g]=active.get(g,0)+(p.numel()if p.grad is not None else 0)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],with_flops=True)as prof:run();torch.cuda.synchronize()
    ops={e.key:int(e.flops)for e in prof.key_averages()if e.flops};del prof
    # Full transformer attention and MLP dominating forward multiply-add count, excluding scalar operations and auxiliary heads.
    dim=768 if family=='intact' else 64;layers=12 if family=='intact' else 2;tokens=(side//14)**2+1
    vision_madds=layers*(24*tokens*dim**2+4*tokens**2*dim)+2*(tokens-1)*14*14*3*dim
    m.eval();p=policy_type(m,'cuda');native=[]
    for rep in range(3):
        p.reset()
        for j in range(51):
            torch.cuda.synchronize();tic=time.perf_counter();_,v=p.step(*bank.frames[j],bank.q[j],bank.prev[j],bank.lang,j);torch.cuda.synchronize();native.append((rep,j,v['start'],time.perf_counter()-tic))
    return dict(real_source_episode=bank.row['id'],side=side,batch=batch,images_per_update=batch*51*2,active_parameter_count=active,declared_parameter_count=total,
                actual_forward_and_backward_seconds=t[1:],profiled_operator_flops=ops,profiled_operator_sum=sum(ops.values()),analytic_dominant_visual_forward_flops_per_image=vision_madds,
                estimate_note='Operator counts include PyTorch matmul, convolution and related supported operators with concrete shapes. Unsupported fused, elementwise, optimizer and physical simulation operations are excluded. Latency is observed on shared hardware. Exact repeated frames here are for shape accounting only; real training sampled independent windows.',
                step_count=len(native),steady_clock_ms={str(fire):float(1000*np.median([dt for rep,j,go,dt in native if rep>=1 and go==fire]))for fire in (False,True)},all_controls_ms_p50_p90=(np.percentile([dt for rep,j,go,dt in native if rep>=1],[50,90])*1000).tolist())

if __name__=='__main__':
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');cfg=json.loads(read_packet());record=profile(cfg);write_packet('audit.json',json.dumps(record,allow_nan=False).encode())
