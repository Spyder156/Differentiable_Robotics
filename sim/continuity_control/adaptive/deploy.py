"""Deploy locked learned and static observation bandwidths without changing ACT."""
from collections import deque
from pathlib import Path
import argparse,json,sys
import numpy as np
import torch
from gate import InnovationGate
HERE=Path(__file__).resolve().parent
def run(root,assets,shard,port,skip):
    sys.path.insert(0,str(root/'code'));from runner import Motor,emit,digest,key
    from protocol import checksum
    probe=root/'adaptive';spec=json.loads((probe/'protocol.json').read_text());assert (probe/'fit.complete').exists()
    for name,h in spec['code'].items():assert checksum(probe/'code'/name)==h
    sys.path.insert(0,str(root/'inputs'));from sim_client import Sim
    motor=Motor(root,assets);gates={};keys={};means={}
    for seed in (11,22):
        for c in ('constant','visual','sensor'):
            p=probe/'models'/f'{c}_{seed}.pt';rc=json.loads(p.with_suffix('.json').read_text());assert checksum(p)==rc['weight'] and checksum(probe/'protocol.json')==rc['protocol']
            g=InnovationGate().cuda().eval();g.load_state_dict(torch.load(p,weights_only=True,map_location='cuda'));gates[seed,c]=g;keys[seed,c]=rc['weight'];means[seed,c]=torch.tensor(rc['regional_source_mean'],device='cuda')[None,:,None]
    env=Sim(port=port,server=str(root/'code/contact_server.py'),log=str(root/f'sim_adaptive_{port}.log'))
    try:
        for ix,case in enumerate(spec['cases']):
            if ix%2!=shard:continue
            cache={};ref=None;seed=case['seed'];k=key(case)
            for mode in spec['conditions']:
                label=k+'_'+mode
                if label in skip:continue
                ob=env.fresh_reset(case['suite'],case['task'],case['init']);ident=motor.assets.task_id(ob['task']);audit=[env.fingerprint(),digest(ob['img']),digest(ob['wrist']),digest(ob['state'])]
                if ref is None:ref=audit
                assert ref==audit;actor=motor.actors[seed,'raw'if mode=='raw_reference'else'smooth']
                ema=xlast=None;qlast=None;held=np.zeros(7,'f');history=deque(maxlen=6);gmodel=gates.get((seed,mode))
                data={n:[]for n in ['a','q','gate','touch','jaw_close','left','right','height','rgb','frames','qhash','imhash','innovation','emitted_residual']}
                for t in range(ob['max_steps']):
                    x=motor.feature(ob['img'],cache);q=torch.as_tensor(ob['state'],device='cuda')[None];ema=x if ema is None else .25*x+.75*ema
                    if xlast is None:xlast=x;qlast=q
                    if mode in ('raw_reference','unfiltered'):g=torch.ones((1,17,1),device='cuda');z=x
                    elif mode=='ema_reference':g=torch.zeros((1,17,1),device='cuda');z=ema
                    elif mode=='mean_sensor':g=means[seed,'sensor'];z=ema+g*(x-ema)
                    else:g=gmodel(x,ema,xlast,q,qlast,torch.as_tensor(held,device='cuda')[None],mode);z=ema+g*(x-ema)
                    z=z.half().float();p=motor.command(actor,z,ob['state'],held,ident,history,t)
                    if p is not None:plan=p
                    cmd=plan[t%10].copy();v=ob['tactile_audit'];data['a'].append(cmd);data['q'].append(ob['state'].copy());data['gate'].append(g[0,:,0].half().cpu().numpy());data['jaw_close'].append(cmd[6]>0)
                    for n in ['touch','left','right','height']:data[n].append(v[n])
                    data['qhash'].append(digest(ob['state']));data['imhash'].append(digest(ob['img']));data['innovation'].append(float(torch.norm(x-ema)));data['emitted_residual'].append(float(torch.norm(z-x)))
                    if t%8==0:data['rgb'].append(ob['img'][::2,::2].copy());data['frames'].append(t)
                    held=cmd;xlast=x;qlast=q;res=env.step(cmd);ob.update(res)
                    if res['done']:break
                data['rgb'].append(ob['img'][::2,::2].copy());data['frames'].append(t+1)
                emit(label,dict(**data,**case,mode=mode,steps=t+1,success=bool(ob['success']),start=audit,end=env.fingerprint(),terminal_height=ob['tactile_audit']['height'],terminal_touch=ob['tactile_audit']['touch'],protocol=checksum(probe/'protocol.json'),gate_weight=keys.get((seed,'sensor'if mode=='mean_sensor' else mode),'')))
    finally:env.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('assets',type=Path);p.add_argument('--lane',type=int,required=True);p.add_argument('--port',type=int,required=True);p.add_argument('--skip',default='');a=p.parse_args()
    with torch.inference_mode():run(a.root,a.assets,a.lane,a.port,set(a.skip.split(',')))
