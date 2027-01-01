"""Run the locked, separate on-policy timing study and publish source/held producer signatures."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from model import IntentMotor,Policy
from queue_clock_native import QueueCollector
from queue_clock_policy import ClockHead,QueuePolicy,update_clock
from return_demo import DemoBank
from return_gate_policy import calibrate
from return_native import fingerprint,seed_for
from return_train import save_train,sha
from return_protocol import write

R=Path('/workspace/intention_study')
Q=R/'queue_clock/qualified'
SEEDS=(11,22,33)


def read(p):return json.loads(p.read_text())


@torch.inference_mode()
def parity(motor,head,bank):
    counts={}
    for clock in ('fixed','live','donor'):
        controls=opens=0;maximum=0.;different=0;tokens=plans=0
        for sample in (0,5,10,20):
            a=QueuePolicy(motor,head,'cuda',0.,7731+sample,clock=clock,donors=[6,13,5,15])
            reference=Policy(motor,'cuda','fixed')
            h=torch.as_tensor(bank.rows[sample][0][:80],device='cuda')
            for tick,frame in enumerate(h):
                act,info=a.step_base(frame,tick)
                other,r=reference.step_base(frame,tick,force_start=info['start'])
                maximum=max(maximum,float(np.abs(act-other).max()));different+=int(np.any(act!=other))
                tokens+=int(np.any(info['token']!=r['token']));plans+=int(np.any(info['plan']!=r['plan']))
                controls+=1;opens+=info['start']
        assert different==tokens==plans==0,(clock,different,tokens,plans,maximum)
        counts[clock]=dict(controls=controls,launches=opens,max_action_discrepancy=maximum,unequal_issued_tokens=tokens,unequal_forecasts=plans)
    return counts


def pool(port):
    env=QueueCollector(R,'cuda',list(range(port,port+4)))
    env.motor_sha=read(Q/'protocol.json')['motor_sha256']
    return env


def init():
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    p=R/'models/command_11_5400.pt';reg=read(Q/'protocol.json');assert sha(p)==reg['motor_sha256']
    motor=IntentMotor.load(p,'cuda','command').eval().requires_grad_(False)
    return reg,motor,fingerprint(motor)


def train(mode,port):
    reg,motor,frozen=init();bank=DemoBank(R);env=pool(port)
    try:
        for seed in SEEDS:
            out=Q/'training'/f'{mode}_{seed}';out.mkdir(parents=True,exist_ok=True)
            final=Q/'models'/f'{mode}_{seed}.pt';receipt=final.with_suffix('.json')
            if receipt.exists():
                assert sha(final)==read(receipt)['sha256'];continue
            head=ClockHead(motor,mode,seed).cuda()
            assert all(p.requires_grad for p in head.motion.parameters()) and not any(p.requires_grad for p in head.issue.parameters())
            assert not any(p.requires_grad for p in motor.parameters())
            assert {p.data_ptr() for p in head.motion.parameters()}.isdisjoint(p.data_ptr() for p in motor.parameters())
            calibration=calibrate(head,bank,'cuda')
            write(out/'calibration.json',calibration,True)
            write(out/'preflight.json',dict(motor_state=frozen,motor_file=reg['motor_sha256'],same_schedule=parity(motor,head,bank),trainable=sum(p.numel() for p in head.parameters() if p.requires_grad)),True)
            opt=torch.optim.Adam([p for p in head.parameters() if p.requires_grad],lr=.0002)
            cursor=out/'cursor.pt';first=0
            if cursor.exists():
                state=torch.load(cursor,map_location='cuda',weights_only=True);assert state['motor']==frozen
                head.load_state_dict(state['head']);opt.load_state_dict(state['optimizer']);first=state['next']
            cases=reg['source'][str(seed)]
            for rnd in range(first,24):
                start=time.time();before=fingerprint(head)
                jobs=[dict(**c,rep=rep,noise_seed=seed_for('queue-clock-v1',seed,rnd,c['id'],rep),path=Q/'source'/f'{mode}_{seed}'/f'r{rnd:02d}'/(c['id']+f'_d{rep}.npz')) for c in cases[6*rnd:6*rnd+6] for rep in (0,1)]
                samples=env.trajectories(motor,head,0.,jobs,before)
                result=update_clock(head,opt,samples,'cuda')
                assert fingerprint(motor)==frozen
                write(out/f'r{rnd:02d}.json',dict(step=rnd+1,seconds=time.time()-start,motor_state=frozen,behavior=before,result=result,files={str(j['path'].relative_to(Q)):sha(j['path']) for j in jobs}))
                save_train(cursor,dict(next=rnd+1,motor=frozen,head=head.state_dict(),optimizer=opt.state_dict()))
                print(mode,seed,rnd+1,'opposites',result['opposite'],'gradient',result['gradient']['motion'],flush=True)
            final.parent.mkdir(exist_ok=True)
            save_train(final,dict(mode=mode,seed=seed,head=head.state_dict(),motor=frozen))
            rounds=[read(out/f'r{j:02d}.json') for j in range(24)]
            donors=[ph for row in rounds[-4:] for ph in row['result']['source_phase']]
            write(receipt,dict(sha256=sha(final),motor=frozen,motor_file=reg['motor_sha256'],mode=mode,seed=seed,donors=donors,source_opposite=sum(row['result']['opposite'] for row in rounds),source_goals=sum(row['result']['goals'] for row in rounds),updates=24,source_episodes=288,changed_rounds=sum(row['result']['step_scale']>0 for row in rounds),registration=sha(Q/'protocol.json')),True)
    finally:env.close()


def held(port,shard):
    reg,motor,frozen=init()
    paths={(m,s):Q/'models'/f'{m}_{s}.pt' for s in SEEDS for m in ('signed','direct')}
    while not all(p.with_suffix('.json').is_file() for p in paths.values()):time.sleep(10)
    heads={};locks={};donors={}
    for (mode,seed),p in paths.items():
        rc=read(p.with_suffix('.json'));assert sha(p)==rc['sha256'] and rc['motor']==frozen
        ck=torch.load(p,map_location='cuda',weights_only=True);head=ClockHead(motor,mode,seed).cuda().eval()
        head.load_state_dict(ck['head']);heads[mode,seed]=head
        locks[p.stem]=rc['sha256']
        if mode=='signed':donors[str(seed)]=rc['donors']
    lock=Q/'held/decision_lock.json'
    packet=dict(registration=sha(Q/'protocol.json'),motor_state=frozen,heads=locks,donors=donors,held=reg['held'],draws={str(s):{c['id']:seed_for('queue-held-v1',s,c['id']) for c in reg['held']} for s in SEEDS})
    if shard==0:
        write(lock,packet,True)
    else:
        while not lock.is_file():time.sleep(2)
        assert read(lock)==packet
    env=pool(port)
    try:
        variants=[('fixed10','signed',11,'fixed')]+[(f'{method}_{s}',mode,s,clock) for s in SEEDS for method,mode,clock in (('signed','signed','live'),('direct','direct','live'),('donor','signed','donor'))]
        for j,(tag,mode,seed,clock) in enumerate(variants):
            if j%2!=shard:continue
            out=Q/'held'/tag;rc=out/'verified.json'
            if rc.is_file():continue
            jobs=[dict(**c,rep=0,noise_seed=seed_for('queue-held-v1',seed,c['id']),path=out/(c['id']+'.npz')) for c in reg['held']]
            head=heads[mode,seed]
            rows=env.trajectories(motor,head,0.,jobs,fingerprint(head),clock=clock,donors=donors[str(seed)],measure=True)
            assert fingerprint(motor)==frozen
            write(rc,dict(cases=44,goals=sum(int(r['goal']) for r in rows.values()),decision_lock=sha(lock),motor_state=frozen,files={str(j['path'].relative_to(Q)):sha(j['path']) for j in jobs}),True)
            print(tag,'held complete',flush=True)
    finally:env.close()
    if shard: return
    while len(list((Q/'held').glob('*/verified.json')))!=10:time.sleep(4)
    write(Q/'finished.json',dict(source=1728,held=440,producer={str(p.relative_to(Q)):sha(p) for p in sorted((Q/'held').glob('*/verified.json'))},registration=sha(Q/'protocol.json')),True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('role',choices=('signed','direct','held0','held1'));p.add_argument('port',type=int);a=p.parse_args()
    if a.role.startswith('held'):held(a.port,int(a.role[-1]))
    else:train(a.role,a.port)
