"""Test emitted and revised stationary histories with the precision actually used during simulation."""
from pathlib import Path
import json,time
import numpy as np
import torch
from audit_time import R,assemble,stat,write
from paths import PhysicalActor
from protocol_time import sha

@torch.inference_mode()
def examine(net,rows):
    out={}
    def add(key,x):out.setdefault(key,[]).extend(x.float().cpu().tolist())
    for i in range(0,len(rows),32):
        b=rows[i:i+32];Z,Q,U,T,L=[torch.as_tensor(np.stack([r[k] for r in b]),device='cuda').float() for k in range(2,7)]
        T*=.05
        grid=torch.tensor([0,1,1,2,3,4,5,5,6,7,8,9],device='cuda')
        def evaluate(z,q,a,t):
            with torch.autocast('cuda',torch.bfloat16):
                m,e,p,b,v=net.encode(z,q,a,t,L);cmd=net.native(net.decode(m,p).float());gate=net.clock(m,b,v).sigmoid()
            return cmd,b,gate,v
        cmd,td,ph,valid=evaluate(Z,Q,U,T)
        ac,ab,ap,av=evaluate(Z[:,grid],Q[:,grid],U[:,grid],T[:,grid])
        add('natural/valid',valid);add('alias/native_action_delta_max',(cmd-ac).abs().amax((1,2)));add('alias/hazard_delta',(ph-ap).abs())
        for n in [2,3,4,6,8,10]:
            args=[f.clone() for f in (Z,Q,U)]
            for x in args:x[:,-n:]=x[:,-n:-n+1].expand_as(x[:,-n:]).clone()
            sc,sb,sg,sv=evaluate(*args,T)
            add(f'held_{n}_samples/full_geometry_bend',sb);add(f'held_{n}_samples/geometrically_supported',sv)
            add(f'held_{n}_samples/proposed_turn_probability',sg)
            if n==10:
                identical=T[:,-1:].expand_as(T)
                cc,cb,cg,cv=evaluate(*args,identical)
                add('static_same_timestamp/native_action_vs_advancing',(sc-cc).abs().amax((1,2)))
                add('static_same_timestamp/bend',cb);add('static_same_timestamp/hazard',cg)
                for template,value in [('keep_original_command',None),('apply_held_zero_command',0)]:
                    u=args[2] if value is None else torch.zeros_like(args[2])
                    _,be,_,_=evaluate(args[0],args[1],u,T)
                    add(f'all_stationary/{template}/bend',be)
    return {k:{**stat(v),'max':float(np.max(v)),'zero_fraction':float(np.mean(np.array(v)==0))} for k,v in out.items()}

def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
    rows=[r for r in assemble() if r[1]>=12 and r[1] in (24,48,96,144)]
    dst=R/'precision';dst.mkdir(exist_ok=True)
    while len(list(dst.glob('*.json')))<18:
        for p in sorted((R/'models').glob('*.pt')):
            fn=dst/(p.stem+'.json')
            if fn.exists() or not (R/'locks'/(p.stem+'.json')).exists():continue
            ck=torch.load(p,map_location='cpu',weights_only=True);net=PhysicalActor(ck['variant']).cuda().eval();net.load_state_dict(ck['state'])
            checks=examine(net,rows)
            write(fn,dict(weight=sha(p),precision='Exact native autocast bfloat16. FP32 raw visual skip and cap-normalized tangent differences.',n=len(rows),checks=checks))
            print(p.stem,checks['alias/native_action_delta_max']['max'],checks['static_same_timestamp/bend']['max'],flush=True)
        if len(list(dst.glob('*.json')))<18:time.sleep(25)
    (R/'precision.complete').touch()
if __name__=='__main__':main()
