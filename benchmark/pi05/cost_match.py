"""Conditional compute-matched conventional policy using the uninterrupted stock optimizer."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.partial')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    temp.replace(path)


def admit(root):
    base=root/'outputs'
    for arm in ('geometry_return','geometry_attention'):
        receipt=read(root/'native/confirmation_trials'/arm/'step002048/verified.json')
        assert receipt['cases']==80
    stock=read(base/'stock/step002048/receipt.json')
    earlier=read(base/'stock/step000512/receipt.json')
    signed=read(base/'turn/step002048/receipt.json')
    missing=signed['train_gpu_seconds']-stock['train_gpu_seconds']
    assert missing>0
    stock_overhead=read(base/'stock/lease_002048.json')['exclusive_device_wall_seconds']-(stock['train_gpu_seconds']-earlier['train_gpu_seconds'])
    source=read(root/'return_evidence/native_return/step002048/verified.json')
    held=root/'native/trials/native_return/step002048'
    times=[read(f)['elapsed_s'] for f in held.glob('*.json') if f.name!='verified.json']
    assert len(times)==80
    required=1.2*(missing+stock_overhead+source['exclusive_device_wall_seconds']+sum(times)+source['motor_load_seconds'])+120
    before_drain=read(root/'code/billing_clock.json')['deadline_epoch']-time.time()-45*60
    allowed=before_drain>=max(3600,required)
    write(root/'return_evidence/cost_admission.json',dict(admitted=allowed,measured_missing_optimizer_seconds=missing,
          last_stock_training_overhead_seconds=stock_overhead,measured_source_lease_seconds=source['exclusive_device_wall_seconds'],
          observed_80_held_rollout_seconds=sum(times),required_seconds=required,remaining_before_drain_seconds=before_drain,
          submitted_at_epoch=time.time(),protocol_sha256=sha(root/'code/bench/cost_protocol.json')))
    return allowed


def train(root):
    import runpy
    import checkpoint
    import fast_restore

    base=root/'outputs'
    marker=base/'native_cost_return/supervised.json'
    if marker.exists():
        record=read(marker)
        assert sha(root/record['base']/'receipt.json')==record['base_receipt_sha256']
        return
    assert read(base/'stock/resume/ready.json')['step']==2048
    target=base/'turn/step002048/receipt.json'
    start=time.monotonic()
    matches=[]
    for file in (base/'stock').glob('step*/receipt.json'):
        r=read(file)
        if r.get('compute_match',{}).get('signed_receipt')==sha(target):
            matches.append(file)
    if not matches:
        checkpoint.save=fast_restore.save
        checkpoint.load_into=fast_restore.load
        sys.argv=['train.py','--root',str(root),'--mode','stock','--caps','8192','--match-gpu-receipt',str(target)]
        runpy.run_path(str(Path(checkpoint.__file__).with_name('train.py')),run_name='__main__')
        for file in (base/'stock').glob('step*/receipt.json'):
            if read(file).get('compute_match',{}).get('signed_receipt')==sha(target):
                matches.append(file)
    assert len(matches)==1
    selected=matches[0]
    record=read(selected)
    c=record['compute_match']
    assert record['updates']>2048 and c['previous_gpu_seconds']<c['target_gpu_seconds']<=c['actual_gpu_seconds']
    assert c['target_gpu_seconds']==read(target)['train_gpu_seconds']
    write(marker,dict(base=str(selected.parent.relative_to(root)),base_receipt_sha256=sha(selected),actual_supervised_updates=record['updates'],
                      target_gpu_seconds=c['target_gpu_seconds'],train_gpu_seconds=c['actual_gpu_seconds'],
                      preceding_update_seconds=c['previous_gpu_seconds'],exclusive_extra_fit_seconds=time.monotonic()-start))


def source(root,port):
    import optax
    from benchmark_runtime import NativePolicy
    from enroll import enroll
    from paired_env import start
    import return_law as law
    from source_fit import LR,load_state,snapshot_state,update,when_collected

    acquired=time.monotonic()
    arm='native_cost_return'
    parent=root/'outputs'/arm
    matched=read(parent/'supervised.json')
    base=root/matched['base']
    out=parent/'step002048'
    out.mkdir(parents=True,exist_ok=True)
    if (out/'receipt.json').exists():
        return
    previous=root/'outputs/native_return/step000512'
    prev=read(previous/'receipt.json')
    warm=law.load(previous/'law.npz')
    assert law.digest(warm)==prev['law_sha256']
    optimizer=optax.adam(LR)
    state=load_state(previous/'return_optimizer.npz',optimizer.init(warm))
    policy=NativePolicy.from_motor(root,arm,base,warm)
    load_seconds=time.monotonic()-acquired
    dest=root/'return_evidence'/arm/'step002048'
    dest.mkdir(parents=True,exist_ok=True)
    from eligibility import resolve
    groups=enroll(root/'registry')['2048']
    updates=[]
    env=start(port)
    try:
        env.fresh_reset('spatial',0,21)
        for i,enrolled in enumerate(groups):
            rows,mask_sha=resolve(root,2048,i,enrolled)
            folder=dest/f'batch{i}'
            folder.mkdir(exist_ok=True)
            marker=folder/'update.json'
            before=law.digest(policy.head)
            if marker.exists():
                stats=read(marker)
                assert stats['before']==before and stats['behavior_motor']==policy.base_sha
                policy.head=law.load(folder/'after.npz')
                assert law.digest(policy.head)==stats['after']
                state=load_state(folder/'optimizer.npz',state)
            else:
                started=time.monotonic()
                for row in rows:
                    when_collected(env,policy,row,folder,before)
                collected=time.monotonic()-started
                started=time.monotonic()
                policy.head,state,stats=update(policy,optimizer,state,rows,folder)
                stats.update(registered_denominator=20,common_mask_sha256=mask_sha,batch_loss=sum(stats['whole_episode_losses'])/20,source_collection_wall_seconds=collected,update_wall_seconds=time.monotonic()-started,
                             optimizer='Adam',learning_rate=LR)
                law.save(folder/'after.npz',policy.head)
                snapshot_state(folder/'optimizer.npz',state)
                write(marker,stats)
            updates.append(stats)
    finally:
        env.close()
    law_digest=law.save(out/'law.npz',policy.head)
    snapshot_state(out/'return_optimizer.npz',state)
    write(dest/'verified.json',dict(arm=arm,actual_supervised_updates=matched['actual_supervised_updates'],model=policy.base_sha,
          inherited_source_law=prev['law_sha256'],source_registration=sha(root/'return_evidence/source_plan.json'),updates=updates,
          exclusive_device_wall_seconds=time.monotonic()-acquired,motor_load_seconds=load_seconds,final_law=law_digest))
    equivalent=read(root/'outputs/native_return/step002048/receipt.json')
    previous_source=prev['measured_return_device_lease_seconds']
    total_fit=equivalent['measured_supervised_device_lease_seconds']+matched['exclusive_extra_fit_seconds']
    total_source=previous_source+read(dest/'verified.json')['exclusive_device_wall_seconds']
    motor=read(base/'receipt.json')
    write(out/'receipt.json',dict(family='pi05',arm=arm,seed=11,step=2048,**matched,
          law_sha256=law_digest,law_file_sha256=sha(out/'law.npz'),source_return_receipt_sha256=sha(dest/'verified.json'),
          source_episodes_total=120,return_updates_total=6,source_windows=motor['actual_origin_and_arrival_examples'],
          supervised_gpu_seconds=matched['train_gpu_seconds'],initial_shared_trunk_sha=motor['trunk_init_sha'],
          parameters=motor['parameters'],measured_supervised_device_lease_seconds=total_fit,measured_return_device_lease_seconds=total_source,
          training_device_hours=(total_fit+total_source)/3600,protocol=sha(root/'code/bench/cost_protocol.json'),
          registration=sha(root/'registry/registration.json'),deployed_code_sha256=prev['deployed_code_sha256']))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['admit','train','source'])
    p.add_argument('--root',type=Path,default=Path('/workspace/libero_backend_v1'))
    p.add_argument('--port',type=int,default=33220)
    args=p.parse_args()
    if args.action=='admit':
        sys.exit(0 if admit(args.root) else 75)
    if args.action=='train':
        train(args.root)
    else:
        source(args.root,args.port)
