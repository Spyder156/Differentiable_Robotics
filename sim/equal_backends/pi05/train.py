"""Budgeted, source-only full random π0.5 fits. Run one paid arm at a time."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from checkpoint import initial,named,save,load_into,save_optimizer,restore_optimizer
from check_contract import history_test
from expert_audit import evaluate
from full_model import MODES,make,objective
from pilot_data import Bank,ROOT,digest,write
from runtime import kernels,calibrate


def build_step(graph,rest,optimizer,aux):
    def update(params,opt,batch,key):
        def loss(p):return objective(nnx.merge(graph,p,rest),batch,key,aux)
        (value,stats),grad=jax.value_and_grad(loss,has_aux=True)(params)
        changes,opt=optimizer.update(grad,opt,params)
        group_squares=[jnp.float32(0)]*5
        for name,g in named(grad.to_pure_dict())[0]:
            index=(0 if "'img'" in name else 1 if "'llm'" in name else
                   2 if "'trunk'" in name else 3 if any(x in name for x in ["'path'","'orientation'","'queue'","'offset'"]) else 4)
            group_squares[index]=group_squares[index]+jnp.square(g).sum()
        return optax.apply_updates(params,changes),opt,jnp.r_[value,stats,jnp.sqrt(jnp.stack(group_squares))]
    return jax.jit(update,donate_argnums=(0,1))


def run(args):
    root=Path(args.root);out=root/'outputs'/args.mode;out.mkdir(parents=True,exist_ok=True)
    total_start=time.monotonic();bank=Bank(root);seed=args.seed;mode=args.mode
    caps=sorted(set([0]+args.caps))
    repo_pin='215abfb217dbac7d5f1273282331b9b1866c0479'
    import subprocess
    if (root/'release/.git').exists():
        assert subprocess.check_output(['git','-C',str(root/'release'),'rev-parse','HEAD'],text=True).strip()==repo_pin
    setup=time.monotonic()
    init=jax.jit(lambda s:nnx.split(make(s,mode),nnx.Param,...))
    graph,params,rest=init(jnp.uint32(seed));jax.block_until_ready(params)
    meta,trunksha=initial(params,root,seed,mode)
    optx=optax.chain(optax.clip_by_global_norm(1.),
               optax.adamw(optax.linear_schedule(1.e-5,5.e-5,8),b1=.9,b2=.95,mu_dtype=jnp.bfloat16,weight_decay=.01))
    step_fn=build_step(graph,rest,optx,mode!='stock')
    predict,score=kernels(graph,rest)
    journal=out/f'run_{int(time.time())}.jsonl'
    elapsed=dict(setup=time.monotonic()-total_start,init_and_parameter_hash=time.monotonic()-setup,
                 compilation=0.,train=0.,data=0.,evaluation=0.,checkpoint=0.)
    records=[];signature=bytes(32);csign=bytes(32);image_sign=bytes(32);real_noise_sign=bytes(32);compiled=None;last=None
    contract={} if mode=='stock' else history_test(graph,rest,params,bank.batch(seed,0,args.batch)[0])
    total_params=sum(v['size'] for v in meta.values())
    print('Initialized',mode,total_params,trunksha,'seconds',elapsed['setup'],flush=True)
    if total_params<2_500_000_000:raise RuntimeError('Full-size parameter guard failed')
    first=0
    seconds_target = None
    if args.match_gpu_receipt is not None:
        assert mode == 'stock' and not args.replay_only
        reference = json.loads(args.match_gpu_receipt.read_text())
        assert reference['mode'] == 'turn' and reference['seed'] == seed and reference['updates'] > 0
        assert reference['source_manifest_sha'] == digest(root/'source/episodes.json')
        seconds_target = float(reference['train_gpu_seconds'])
    resume=out/'resume'
    if not (resume/'ready.json').is_file() and (out/'resume.older/ready.json').is_file():
        resume=out/'resume.older'
    if (resume/'ready.json').is_file() and not args.replay_only:
        prev=json.loads((resume/'ready.json').read_text());start=prev['step'];snap=out/f'step{start:06d}'
        old=json.loads((snap/'receipt.json').read_text());assert old['trunk_init_sha']==trunksha
        params=load_into(params,root,snap)
        opt,_=restore_optimizer(jax.eval_shape(optx.init,params),resume)
        assert prev['training']['snapshot_sha']==digest(snap/'receipt.json')
        signature=bytes.fromhex(old['draw_digest']);csign=bytes.fromhex(old['noise_key_digest'])
        image_sign=bytes.fromhex(old['source_tensor_digest']);real_noise_sign=bytes.fromhex(old['real_flow_noise_time_digest'])
        prior=prev['training']['seconds']
        elapsed={k:elapsed[k]+prior[k] for k in elapsed}
        records=[old['first_update']] if old['first_update'] else []
        first=start+1
        print('Restored complete optimizer and parameters at',start,flush=True)
    else:
        opt=jax.jit(optx.init)(params)
    jax.block_until_ready(opt)
    for step in range(first,max(caps)+1):
        if step:
            t=time.monotonic();b,ids=bank.batch(seed,step,args.batch)
            signature=hashlib.sha256(signature+np.asarray(ids,'int32').tobytes()).digest()
            key=jax.random.fold_in(jax.random.PRNGKey(11221+seed),step)
            csign=hashlib.sha256(csign+np.asarray(key).tobytes()).digest()
            sample_hash=hashlib.sha256(image_sign)
            for k in sorted(b):sample_hash.update(k.encode());sample_hash.update(np.ascontiguousarray(b[k]).data)
            image_sign=sample_hash.digest()
            _,nk,tk=jax.random.split(key,3)
            noise=np.asarray(jax.random.normal(nk,b['a'].shape))
            tau=np.asarray(jax.random.beta(tk,1.5,1,(len(b['a']),))*.999+.001)
            real_noise_sign=hashlib.sha256(real_noise_sign+noise.tobytes()+tau.tobytes()).digest()
            b=jax.device_put(b);jax.block_until_ready(b);elapsed['data']+=time.monotonic()-t
            if compiled is None:
                t=time.monotonic();compiled=step_fn.lower(params,opt,b,key).compile()
                elapsed['compilation']+=time.monotonic()-t;print('Compiled',mode,elapsed['compilation'],flush=True)
            t=time.monotonic();params,opt,metrics=compiled(params,opt,b,key);jax.block_until_ready((params,opt,metrics))
            elapsed['train']+=time.monotonic()-t;values=np.array(metrics).tolist()
            if not np.isfinite(values).all():raise FloatingPointError((step,values))
            last=dict(step=step,source=ids,rng_key=np.asarray(key).tolist(),metrics=values,train_gpu_seconds=elapsed['train'])
            records.append(last)
            with journal.open('a') as stream:stream.write(json.dumps(last)+'\n')
            if step<=3 or step%8==0:print(mode,step,'loss',values[0],'GPU sec',round(elapsed['train'],1),flush=True)
        if seconds_target is not None and elapsed['train'] >= seconds_target:
            caps.append(step)
        if step not in caps:continue
        folder=out/f'step{step:06d}';previous=folder/'receipt.json'
        if args.replay_only:
            assert previous.exists(), f'Missing original {previous}'
            original=json.loads(previous.read_text())
            hashes={name:hashlib.sha256(np.asarray(jax.device_get(v)).reshape(-1).view(np.uint8)).hexdigest()
                    for name,v in named(params.to_pure_dict())[0]}
            matches={name:original['leaves'][name]['final_sha256']==value for name,value in hashes.items()}
            assert set(matches)==set(original['leaves'])
            same_inputs=(original['draw_digest']==signature.hex() and original['source_tensor_digest']==image_sign.hex()
                         and original['real_flow_noise_time_digest']==real_noise_sign.hex() and original['noise_key_digest']==csign.hex())
            replay=dict(mode=mode,step=step,seed=seed,from_random=True,optimizer_restored=False,source_noise_equal=same_inputs,
                        expected_receipt_sha=digest(previous),full_leaves=len(matches),exact_leaves=sum(matches.values()),
                        matching_parameters=sum(meta[name]['size'] for name,ok in matches.items() if ok),
                        parameters=total_params,trained_parameter_sha=hashes,
                        differing_leaves=[k for k,ok in matches.items() if not ok],training_seconds=elapsed['train'],
                        compilation_seconds=elapsed['compilation'],device=jax.devices()[0].device_kind)
            write(root/'outputs/replay'/f'{mode}_{step:06d}.json',replay)
            print('Replayed',mode,step,'exact leaves',replay['exact_leaves'],'/',len(matches),flush=True)
            assert same_inputs, 'Replay input/noise drift'
            continue
        if previous.exists():
            old=json.loads(previous.read_text());assert old['trunk_init_sha']==trunksha and old['draw_digest']==signature.hex()
            # Restarts replay the same update sequence and compare every model parameter.
            for name,v in named(params.to_pure_dict())[0]:
                raw=np.asarray(jax.device_get(v)).reshape(-1).view(np.uint8)
                assert hashlib.sha256(raw).hexdigest()==old['leaves'][name]['final_sha256'],name
            print('Matched earlier immutable snapshot',mode,step,flush=True);continue
        t=time.monotonic()
        def valid(p,data,key):
            return objective(nnx.merge(graph,p,rest),data,key,False,False)[0]
        if step==0:valid_fn=jax.jit(valid)
        # Fixed windows/noise are shared across arms and checkpoints.
        validation=[]
        if 'valid_fn' not in locals():valid_fn=jax.jit(valid)
        for draw in range(args.validation_batches):
            vdata,vrows=bank.batch(701,draw,args.batch,'validation')
            val=float(valid_fn(params,vdata,jax.random.PRNGKey(117+draw)))
            assert np.isfinite(val)
            validation.append(dict(rows=vrows,flow_mse=val))
        cal=calibrate(bank,params,predict,score,seed) if mode in ('turn','direct') else dict(threshold=0.,source_mean_phase=5)
        if step>=32:
            write(out/f'step{step:06d}'/'expert_actions.json',evaluate(bank,predict,params))
        elapsed['evaluation']+=time.monotonic()-t
        device=jax.devices()[0]
        details=dict(mode=mode,trunk_init_sha=trunksha,parameters=total_params,
            full_random=True,any_pretrained_weights=False,upstream_git_commit=repo_pin,
            compile_warmup_optimizer_eval_seconds=elapsed.copy(),train_gpu_seconds=elapsed['train'],
            updates=step,paired_windows=step*args.batch,actual_origin_and_arrival_examples=step*args.batch*2,
            batch_pairs=args.batch,denoising_horizon=10,action_dim=32,executed_dimensions=7,
            source_norm_sha=digest(root/'outputs/norm.json'),source_manifest_sha=digest(root/'source/episodes.json'),
            draw_digest=signature.hex(),noise_key_digest=csign.hex(),source_tensor_digest=image_sign.hex(),real_flow_noise_time_digest=real_noise_sign.hex(),representation_contract=contract,heldout_demo_validation=validation,
            calibration=cal,device=device.device_kind,memory_stats={k:int(v) for k,v in (device.memory_stats() or {}).items() if isinstance(v,int)},
            measurement_columns=['objective','upstream_flow','ordered_loss','hazard_loss','mean_open','gradient/vision','gradient/language_and_expert','gradient/action_projections','gradient/clock','gradient/history'],
            first_update=records[0] if records else None,last_update=last,code={s.name:digest(s) for s in Path(__file__).parent.glob('*.py')})
        if seconds_target is not None:
            details['compute_match'] = dict(signed_receipt=digest(args.match_gpu_receipt),target_gpu_seconds=seconds_target,
                    reached=elapsed['train'] >= seconds_target,actual_gpu_seconds=elapsed['train'],
                    previous_gpu_seconds=records[-2]['train_gpu_seconds'] if len(records)>1 else 0.,
                    rule='First completed uninterrupted stock optimizer update crossing the frozen signed training-only clock.')
        t=time.monotonic();save(params,folder,root,seed,step,meta,details);elapsed['checkpoint']+=time.monotonic()-t
        print('Frozen',folder,'wall',int(time.monotonic()-total_start),'sec',flush=True)
        write(out/'progress.json',dict(mode=mode,step=step,seconds=elapsed,receipt_sha=digest(previous)))
        stop=(root/'stop_new_work').exists() or (root/'stop_new_work.json').exists()
        if step and (step==max(caps) or stop) and args.save_resume:
            t=time.monotonic()
            save_optimizer(opt,out,step,dict(snapshot_sha=digest(previous),seconds=elapsed))
            print('Optimizer saved',mode,step,round(time.monotonic()-t,2),flush=True)
        if stop or (seconds_target is not None and elapsed['train'] >= seconds_target):break


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default=str(ROOT));p.add_argument('--mode',choices=MODES,required=True)
    p.add_argument('--seed',type=int,default=11);p.add_argument('--batch',type=int,default=1)
    p.add_argument('--caps',nargs='+',type=int,default=[8,32]);p.add_argument('--validation-batches',type=int,default=4)
    p.add_argument('--save-resume',action='store_true');p.add_argument('--replay-only',action='store_true')
    p.add_argument('--match-gpu-receipt',type=Path);run(p.parse_args())
