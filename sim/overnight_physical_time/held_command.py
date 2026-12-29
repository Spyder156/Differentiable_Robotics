"""Separate absolute time from held-command interval encoding at an identical final timestamp."""
from pathlib import Path
import sys
import numpy as np
import torch
from audit_time import R,assemble,stat,write
from paths import PhysicalActor
from protocol_time import sha

@torch.inference_mode()
def check(actor,rs):
    buckets={}
    def record(k,v):buckets.setdefault(k,[]).extend(v.float().cpu().tolist())
    for start in range(0,len(rs),32):
        batch=rs[start:start+32];Z,Q,U,T,L=[torch.as_tensor(np.stack([r[k] for r in batch]),device='cuda').float() for k in range(2,7)]
        n=len(batch);Z=Z[:,-1:].expand(n,8,2304);Q=Q[:,-1:].expand(n,8,8);U=U[:,-1:].expand(n,8,7)
        endpoint=T[:,-1:]*.05;grid=torch.arange(-7,1,device='cuda')
        def plan(dt,mode):
            times=endpoint+grid*dt
            first=[]
            def alter(module,inp):
                z,q,u,t,lang=inp
                if not first:first.append(u);return
                if mode=='use_unscaled_held_command':return (z,q,first[0],t,lang)
                if mode=='zero_abs_time_motor':return (z,q,u,torch.zeros_like(t),lang)
            hook=actor.visual.register_forward_pre_hook(alter)
            try:
                with torch.autocast('cuda',torch.bfloat16):
                    m,e,p,b,v=actor.encode(Z,Q,U,times,L);a=actor.native(actor.decode(m,p).float())
            finally:hook.remove()
            return a,e,b
        fast,epath,b=plan(.05,'intact');slow,e2,b2=plan(.1,'intact')
        bypass,ec,bc=plan(.05,'use_unscaled_held_command');sbypass,es,bs=plan(.1,'use_unscaled_held_command')
        no_clock,_,_=plan(.05,'zero_abs_time_motor')
        def mae(x,y):return (x[...,:6]-y[...,:6]).abs().mean((1,2))
        record('same_final_time_different_elapsed_interval_arm_mae',mae(fast,slow))
        record('command_times_interval_route_replaced_by_unscaled_arm_mae',mae(fast,bypass))
        record('slow_unscaled_arm_mae',mae(slow,sbypass))
        record('timed_motor_absolute_time_zero_arm_mae',mae(fast,no_clock))
        record('had_nonzero_physical_arm_command',U[:,-1,:6].norm(dim=-1)>1e-4)
        record('had_closed_gripper_command',U[:,-1,6]>0)
        record('full_path_change_under_command_route_ablation',(epath-ec).abs().amax((1,2)))
        record('bend_change_under_command_route_ablation',(b-bc).abs())
        record('whole_stationary_bend_long_vs_short',(b2-b).abs())
        record('two_spacing_by_route_interaction_native_arm_mae',((slow-fast)-(sbypass-bypass))[...,:6].abs().mean((1,2)))
    return {k:{**stat(v),'maximum':float(np.max(v))} for k,v in buckets.items()}

def main():
    torch.set_num_threads(1);rows=[r for r in assemble() if r[1] in (24,48,96,144)]
    vals={}
    for seed in (11,22,33):
        pt=R/'models'/f'physical_turn_{seed}.pt';net=PhysicalActor('physical_turn').cuda().eval();net.load_state_dict(torch.load(pt,map_location='cpu',weights_only=True)['state'])
        vals[seed]=dict(weight=sha(pt),measures=check(net,rows))
    write(R/'held_command.json',dict(windows=len(rows),measurements=vals,design='Outcome-free observed-history interventions using held actual RGB, q and actual previous command, fixed endpoint second and eight distinct observations. 50ms versus 100ms spacing changes covered time while current state remains identical. A forward hook bypasses only command × elapsed interval in the separate timed motor projector; unscaled command, geometry, instruction, timestamps and all weights are preserved. A distinct hook zeros only its elapsed/absolute time input. Measures are plan sensitivities, not outcome efficacy.'))
if __name__=='__main__':main()
