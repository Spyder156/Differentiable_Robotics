"""Run complete online rollout/update cycles, export unchanged, demo, and return-trained actors."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from model import IntentMotor
from return_policy import Issuer,export_checkpoint
from return_protocol import SEEDS,SUITES,write
from return_native import Collector,fingerprint,seed_for
from return_demo import DemoBank,choose_sigma
from return_update import update_pg,update_bc

ROOT=Path('/workspace/intention_study')


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def save_train(path,obj):
    tmp=path.with_suffix('.part');torch.save(obj,tmp);tmp.replace(path)


def held_model(out,name,motor,issuer,metadata):
    p=out/'models'/(name+'.pt');p.parent.mkdir(parents=True,exist_ok=True)
    receipt=p.with_suffix('.json')
    if receipt.is_file():
        r=json.loads(receipt.read_text());assert r['sha256']==sha(p) and r['issuer']==fingerprint(issuer);return
    export_checkpoint(p,motor,issuer,metadata)
    write(receipt,dict(**metadata,name=name,sha256=sha(p),issuer=fingerprint(issuer),frozen_executor=fingerprint(motor)),True)


def validation(env,motor,issuer,tag,out):
    jobs=[]
    for suite in SUITES:
        for task in range(6):
            cid=f'{suite}_t{task:02d}_i28'
            jobs.append(dict(suite=suite,task=task,layout=28,id=cid,rep=0,noise_seed=0,path=out/'validation'/tag/(cid+'.npz')))
    rows=env.trajectories(motor,issuer,0.,jobs,fingerprint(issuer))
    write(out/'validation'/(tag+'.json'),dict(name=tag,n=len(rows),goals=sum(int(r['goal']) for r in rows.values()),
          steps=sum(int(r['steps']) for r in rows.values()),queries=sum(len(r['launch']) for r in rows.values()),
          cases={cid:int(row['goal']) for (cid,_),row in rows.items()}),True)


def run(r,ports):
    torch.set_num_threads(1);device='cuda';out=r/'return'
    spec=json.loads((out/'protocol.json').read_text())
    base=r/'models/intention_11_300.pt'
    while not (base.with_suffix('.json').is_file() and (r/'features.ready.json').is_file() and (r/'native/code.ready').is_file() and Path('/opt/aktok_recovery_sim/venv/bin/python').exists()):
        time.sleep(8)
    source_hash=sha(base)
    assert json.loads(base.with_suffix('.json').read_text())['sha256']==source_hash
    motor=IntentMotor.load(base,device).requires_grad_(False).eval()
    bank=DemoBank(r);initial=Issuer(motor).to(device).requires_grad_(True)
    meta=dict(prior_file=base.name,prior_sha=source_hash,registration=sha(out/'protocol.json'),source_feature_receipt=sha(r/'features.ready.json'))
    cal=choose_sigma(motor,initial,bank,device)
    write(out/'calibration.json',dict(**cal,source=meta,demonstration_ids=bank.file_ids),True)
    sigma=cal['selected']['sigma'];meta['calibration_sha']=sha(out/'calibration.json')
    held_model(out,'return_prior',motor,initial,dict(**meta,objective='unmodified',step=0))
    frozen=fingerprint(motor);env=Collector(r,device,ports)
    try:
        validation(env,motor,initial,'return_prior',out)
        for seed in SEEDS:
            pg=Issuer(motor).to(device).requires_grad_(True);bc=Issuer(motor).to(device).requires_grad_(True)
            pgo=torch.optim.Adam(pg.parameters(),lr=.0002);bco=torch.optim.Adam(bc.parameters(),lr=.0002)
            sdir=out/'training'/f's{seed}';sdir.mkdir(parents=True,exist_ok=True)
            cursor=sdir/'state.pt';start=0
            if cursor.is_file():
                old=torch.load(cursor,map_location=device,weights_only=True)
                assert old['prior']==source_hash
                for module,k in ((pg,'pg'),(bc,'bc'),(pgo,'pgo'),(bco,'bco')):module.load_state_dict(old[k])
                start=old['next_round']
            roster=[case for cycle in spec['prospective_rosters'][str(seed)] for case in cycle]
            for rnd in range(start,24):
                jobs=[]
                for case in roster[6*rnd:6*rnd+6]:
                    for rep in (0,1):
                        jobs.append(dict(**case,rep=rep,noise_seed=seed_for(seed,rnd,case['id'],rep),
                            path=out/'source'/f's{seed}'/f'r{rnd:02d}'/(case['id']+f'_d{rep}.npz')))
                began=time.time();pre=fingerprint(pg)
                result=env.trajectories(motor,pg,sigma,jobs,pre)
                pgstats=update_pg(pg,pgo,result,sigma,device)
                bcstats=update_bc(motor,bc,bco,bank,np.random.default_rng(seed_for('demo',seed,rnd)),
                                  pgstats['mixer_input_windows'],sigma,device)
                assert frozen==fingerprint(motor)
                row=dict(seed=seed,round=rnd,behavior=pre,seconds=time.time()-began,pg=pgstats,bc=bcstats,
                         episode_hash={j['path'].name:sha(j['path']) for j in jobs})
                write(sdir/f'r{rnd:02d}.json',row)
                save_train(cursor,dict(prior=source_hash,next_round=rnd+1,pg=pg.state_dict(),bc=bc.state_dict(),pgo=pgo.state_dict(),bco=bco.state_dict()))
                print(seed,rnd+1,'goals',pgstats['source_goals'],'different pairs',pgstats['discordant'],'mix-grad',pgstats['grad']['motion'],'seconds',round(row['seconds'],1),flush=True)
            for name,issuer,objective in ((f'return_pg_{seed}',pg,'online-official-terminal'),(f'return_bc_{seed}',bc,'demonstration-only')):
                held_model(out,name,motor,issuer,dict(**meta,objective=objective,step=24,seed=seed))
            for name,issuer in ((f'return_pg_{seed}',pg),(f'return_bc_{seed}',bc)):
                validation(env,motor,issuer,name,out)
        models=out/'models'
        receipts={p.name:sha(p) for p in sorted(models.glob('*.json'))};assert len(receipts)==7
        write(out/'all_weights_lock.json',dict(source=meta,sigma=sigma,models=receipts,prior=frozen,
            counts=dict(training_native=864,independent_reset_pairs=432,source_development=126,fit_seeds=3,updates_per_seed=24)),True)
    finally:env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--ports',nargs='+',type=int,default=list(range(31940,31944)))
    a=p.parse_args();run(a.root,a.ports)
