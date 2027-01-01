"""Frozen-motor native training and held deployments for six renewals per sixty ticks."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from model import IntentMotor,Policy
from allocation60_native import AllocationCollector
from allocation60_policy import AllocationGate,AllocationPolicy,audit_schedule,compositions,update
from return_demo import DemoBank
from return_native import fingerprint,seed_for
from return_protocol import write
from return_train import save_train,sha
R=Path('/workspace/intention_study')
O=R/'allocation60'
SEEDS=(11,22)
def read(p):return json.loads(p.read_text())

def init():
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    p=R/'models/command_11_5400.pt';reg=read(O/'protocol.json')
    assert sha(p)==reg['motor_sha256']
    motor=IntentMotor.load(p,'cuda','command').eval().requires_grad_(False)
    return reg,motor,fingerprint(motor)

def collect(port,reg):
    env=AllocationCollector(R,'cuda',list(range(port,port+4)));env.motor_sha=reg['motor_sha256'];return env

@torch.inference_mode()
def parity(motor,head,bank):
    results={}
    for clock in ('fixed','live','donor'):
        n=0;free=0;diff=0.;issue=0
        for sample in (0,5,10,20):
            p=AllocationPolicy(motor,head,'cuda',0.,7731+sample,clock,[[0,2,12,30,44,59],[0,10,20,30,40,50]])
            ref=Policy(motor,'cuda','fixed');trace=[]
            for tick,h in enumerate(torch.as_tensor(bank.rows[sample][0][:100],device='cuda')):
                a,v=p.step_base(h,tick);b,w=ref.step_base(h,tick,force_start=v['start'])
                np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(v['plan'],w['plan'])
                np.testing.assert_array_equal(v['token'],w['token'])
                if v['start']:trace.append(tick);issue+=1
                if p.hazard_record:
                    delta=abs(p.hazard_record[2]-p.hazard_record[6]);diff=max(diff,delta);free+=1
                n+=1
            audit_schedule(trace,tick+1)
        assert diff<1e-6
        results[clock]=dict(ticks=n,opens=issue,discretionary_draws=free,max_initial_logit_minus_shared_prior=diff,unequal_native_commands=0)
    return results

def train(mode,port):
    reg,motor,frozen=init();bank=DemoBank(R);env=collect(port,reg)
    try:
        for seed in SEEDS:
            out=O/'training'/f'{mode}_{seed}';out.mkdir(parents=True,exist_ok=True)
            final=O/'models'/f'{mode}_{seed}.pt';rc=final.with_suffix('.json')
            if rc.exists():assert sha(final)==read(rc)['sha256'];continue
            head=AllocationGate(motor,mode,seed).cuda()
            params=[p for p in head.parameters() if p.requires_grad]
            assert not any(p.requires_grad for p in head.initial.parameters())
            assert {p.data_ptr() for p in params}.isdisjoint(p.data_ptr() for p in motor.parameters())
            write(out/'preflight.json',dict(motor=frozen,trainable=sum(p.numel() for p in params),parameter_state=fingerprint(head),
                admissible_calendars=compositions(60,6),same_schedule=parity(motor,head,bank)),True)
            opt=torch.optim.Adam(params,lr=.0002)
            cursor=out/'cursor.pt';first=0
            if cursor.exists():
                st=torch.load(cursor,map_location='cuda',weights_only=True)
                assert st['motor']==frozen;head.load_state_dict(st['head']);opt.load_state_dict(st['opt']);first=st['next']
            rows=reg['source'][str(seed)]
            for rnd in range(first,16):
                start=time.monotonic();before=fingerprint(head)
                jobs=[dict(**c,rep=j,noise_seed=seed_for('alloc60-source',seed,rnd,c['id'],j),path=O/'source'/f'{mode}_{seed}'/f'r{rnd:02d}'/(c['id']+f'_d{j}.npz')) for c in rows[rnd*6:rnd*6+6] for j in (0,1)]
                roll=env.trajectories(motor,head,0.,jobs,before)
                result=update(head,opt,roll,'cuda')
                assert fingerprint(motor)==frozen
                write(out/f'r{rnd:02d}.json',dict(step=rnd+1,seconds=time.monotonic()-start,motor=frozen,behavior=before,result=result,files={str(j['path'].relative_to(O)):sha(j['path']) for j in jobs}))
                save_train(cursor,dict(next=rnd+1,motor=frozen,head=head.state_dict(),opt=opt.state_dict()))
                print(mode,seed,rnd+1,result['opposite'],result['gradient']['motion'],flush=True)
            final.parent.mkdir(exist_ok=True)
            save_train(final,dict(head=head.state_dict(),mode=mode,seed=seed,motor=frozen))
            rounds=[read(out/f'r{i:02d}.json')['result'] for i in range(16)]
            cal=[ph for r in rounds[-4:] for ph in r['source_calendars']]
            write(rc,dict(sha256=sha(final),motor=frozen,motor_file=reg['motor_sha256'],registration=sha(O/'protocol.json'),donors=cal,
              source_goals=sum(r['goals'] for r in rounds),source_discordant=sum(r['opposite'] for r in rounds),source_episodes=192,updates=16,
              steps_mixer_changed=sum(r['mixer_parameter_change']>0 for r in rounds),first_nonzero_mixer_update=next((i+1 for i,r in enumerate(rounds) if r['mixer_parameter_change']>0),None)),True)
    finally:env.close()

def held(shard,port):
    reg,motor,frozen=init();heads={};locks={};donors={}
    for seed in SEEDS:
        for mode in ('signed','direct'):
            p=O/'models'/f'{mode}_{seed}.pt'
            while not p.with_suffix('.json').exists():time.sleep(3)
            r=read(p.with_suffix('.json'));assert r['sha256']==sha(p) and r['motor']==frozen
            head=AllocationGate(motor,mode,seed).cuda().eval()
            head.load_state_dict(torch.load(p,map_location='cuda',weights_only=True)['head'])
            heads[mode,seed]=head;locks[p.stem]=r['sha256']
            if mode=='signed':donors[str(seed)]=r['donors']
    packet=dict(models=locks,motor=frozen,protocol=sha(O/'protocol.json'),donors=donors,held=reg['held'],
        draws={str(s):{c['id']:seed_for('alloc60-held',s,c['id']) for c in reg['held']} for s in SEEDS})
    lock=O/'held/decision_lock.json'
    if shard==0:write(lock,packet,True)
    else:
        while not lock.is_file():time.sleep(2)
        assert read(lock)==packet
    variants=[('fixed10','signed',11,'fixed')]+[(f'{tag}_{s}',mode,s,clock) for s in SEEDS for tag,mode,clock in (('signed','signed','live'),('direct','direct','live'),('donor','signed','donor'))]
    env=collect(port,reg)
    try:
        for tag,mode,seed,clock in variants:
            got=O/'held'/tag/f'shard{shard}.json'
            if got.is_file():continue
            jobs=[dict(**c,rep=0,noise_seed=packet['draws'][str(seed)][c['id']],path=O/'held'/tag/(c['id']+'.npz')) for c in reg['held'][shard::2]]
            res=env.trajectories(motor,heads[mode,seed],0.,jobs,fingerprint(heads[mode,seed]),clock=clock,donors=donors[str(seed)],measure=True)
            assert fingerprint(motor)==frozen
            write(got,dict(files={str(j['path'].relative_to(O)):sha(j['path']) for j in jobs},cases=len(jobs),goals=sum(int(r['goal']) for r in res.values()),motor=frozen,decision_lock=sha(lock)),True)
    finally:env.close()
    if shard:return
    while len(list((O/'held').glob('*/shard?.json')))!=14:time.sleep(3)
    write(O/'finished.json',dict(source=768,held=308,producer={str(p.relative_to(O)):sha(p) for p in (O/'held').glob('*/shard?.json')},decision_lock=sha(lock),protocol=sha(O/'protocol.json')),True)

if __name__=='__main__':
    import sys
    role,port=sys.argv[1:]
    if role.startswith('held'):held(int(role[-1]),int(port))
    else:train(role,int(port))
