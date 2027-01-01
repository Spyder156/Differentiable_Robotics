"""Train decision and token jointly on actual complete trajectories, then deploy locked policies."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from model import IntentMotor
from return_demo import DemoBank
from return_gate_native import GateCollector
from return_gate_policy import GateIssuer,calibrate
from return_gate_update import update
from return_native import fingerprint,seed_for
from return_policy import Issuer
from return_protocol import SEEDS,write
from return_train import ROOT,sha,save_train


def fit_arm(r,out,env,motor,mode,seed,sigma,bank,reg):
    label=f'{mode}_{seed}';stage=out/'training'/label;stage.mkdir(parents=True,exist_ok=True)
    parent=fingerprint(motor);issuer=GateIssuer(motor,mode,seed).cuda().requires_grad_(True)
    stats=calibrate(issuer,bank,'cuda')
    write(stage/'calibration.json',stats,True)
    opt=torch.optim.Adam(issuer.parameters(),lr=.0002)
    cursor=stage/'state.pt';start=0
    if cursor.exists():
        old=torch.load(cursor,map_location='cuda',weights_only=True)
        assert old['parent']==parent and old['mode']==mode
        issuer.load_state_dict(old['issuer']);opt.load_state_dict(old['optimizer']);start=old['next']
    roster=[c for cycle in reg['train_rosters'][str(seed)] for c in cycle]
    assert len(roster)==144
    for rnd in range(start,24):
        began=time.time();behavior=fingerprint(issuer)
        jobs=[dict(**c,rep=rep,noise_seed=seed_for(seed,rnd,c['id'],rep),path=out/'source'/label/f'r{rnd:02d}'/(c['id']+f'_d{rep}.npz'))
              for c in roster[6*rnd:6*rnd+6] for rep in (0,1)]
        rows=env.trajectories(motor,issuer,sigma,jobs,behavior)
        result=update(issuer,opt,rows,sigma,'cuda')
        assert parent==fingerprint(motor)
        write(stage/f'r{rnd:02d}.json',dict(mode=mode,seed=seed,round=rnd,seconds=time.time()-began,behavior=behavior,result=result,
             episodes={j['path'].name:sha(j['path']) for j in jobs}))
        save_train(cursor,dict(parent=parent,mode=mode,next=rnd+1,issuer=issuer.state_dict(),optimizer=opt.state_dict()))
        print('trained',label,rnd+1,'reward',result['source_goals'],'opposites',result['discordant'],'clock grad',result['hazard_gradient_into_motion'],flush=True)
    target=out/'models'/(label+'.pt');target.parent.mkdir(parents=True,exist_ok=True)
    receipt=target.with_suffix('.json')
    if not receipt.is_file():
        save_train(target,dict(format='joint-return-gate-v1',mode=mode,fit_seed=seed,
                  parent=parent,issuer={k:v.detach().cpu() for k,v in issuer.state_dict().items()},sigma=sigma))
        write(receipt,dict(mode=mode,fit_seed=seed,sha256=sha(target),issuer=fingerprint(issuer),parent=parent,
              registration=sha(out/'protocol.json'),source_rounds={p.name:sha(p) for p in sorted(stage.glob('r??.json'))}),True)
    assert json.loads(receipt.read_text())['sha256']==sha(target)
    return issuer


def run(root=ROOT):
    out=root/'return_gate';reg=json.loads((out/'protocol.json').read_text())
    primary=root/'return';base=root/'models/intention_11_300.pt'
    assert sha(primary/'protocol.json')==reg['source_fixed_sha'] and (primary/'all_weights_lock.json').is_file()
    motor=IntentMotor.load(base,'cuda').requires_grad_(False).eval()
    sigma=json.loads((primary/'calibration.json').read_text())['selected']['sigma']
    torch.set_num_threads(1);bank=DemoBank(root);pool=GateCollector(root,'cuda',list(range(31940,31944)))
    try:
        for seed in SEEDS:
            trained={mode:fit_arm(root,out,pool,motor,mode,seed,sigma,bank,reg) for mode in ('signed','direct')}
            fixed_file=primary/'models'/f'return_pg_{seed}.pt'
            fixed_receipt=json.loads(fixed_file.with_suffix('.json').read_text());assert sha(fixed_file)==fixed_receipt['sha256']
            fixed=Issuer(motor).cuda();fixed.load_state_dict(torch.load(fixed_file,map_location='cuda',weights_only=True)['issuer'])
            donors=[]
            for rnd in range(20,24):
                donors.extend(json.loads((out/'training'/f'signed_{seed}'/f'r{rnd:02d}.json').read_text())['result']['second_phases'])
            assert donors and min(donors)>=5 and max(donors)<=15
            lock=out/'held'/f's{seed}'/'decision_lock.json'
            write(lock,dict(source_sha=sha(out/'protocol.json'),parent=fingerprint(motor),sigma=sigma,donor_phases=donors,
                trained={m:sha(out/'models'/f'{m}_{seed}.pt') for m in trained},fixed=sha(fixed_file),cases=[c['id'] for c in reg['enrollment']],
                common_draws={c['id']:seed_for('gate-prospective-v1',seed,c['id']) for c in reg['enrollment']}),True)
            for label,issuer,clock in (('signed_live',trained['signed'],'live'),('direct_live',trained['direct'],'live'),
                    ('fixed_trained',fixed,'fixed'),('signed_fixed10',trained['signed'],'fixed'),('signed_source_clock',trained['signed'],'donor')):
                folder=out/'held'/f's{seed}'/label
                jobs=[dict(**c,rep=0,noise_seed=seed_for('gate-prospective-v1',seed,c['id']),path=folder/(c['id']+'.npz')) for c in reg['enrollment']]
                points=pool.trajectories(motor,issuer,0.,jobs,fingerprint(issuer),clock=clock,donors=donors,measure=True)
                write(folder/'verified.json',dict(enrolled=len(jobs),goals=sum(int(row['goal']) for row in points.values()),
                    producer=sha(lock),files={j['path'].name:sha(j['path']) for j in jobs}),True)
                print('held',seed,label,len(points),'native goals',sum(int(row['goal']) for row in points.values()),flush=True)
        writes=[p for p in out.glob('held/s*/*/verified.json')]
        assert len(writes)==15
        write(out/'native_complete.json',dict(source=1728,held=660,official=True,
              cells={str(p.relative_to(out)):sha(p) for p in sorted(writes)},training={str(p.relative_to(out)):sha(p) for p in sorted((out/'models').glob('*.json'))}),True)
    finally:pool.close()


if __name__=='__main__':run()
