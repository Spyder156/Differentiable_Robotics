"""Paired public-motor placement, with the source-selected sparse exterior camera."""
import argparse
from hashlib import sha256
import json
from multiprocessing.connection import Client
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from bridge import Innovation,InnovationStream
from cached_teacher import CachedTeacher
from native_anchor import AnchorAssets
from official_clock import Scheduler
from fit import Head
from sim_client import Sim


def digest(p):return sha256(Path(p).read_bytes()).hexdigest()


def atomic(path,obj):
    temp=path.with_suffix('.part');temp.write_text(json.dumps(obj,indent=2));temp.replace(path)


def check_inputs(root):
    spec=json.loads((root/'protocol.json').read_text())
    if any(digest(root/k)!=v for k,v in spec['files'].items()):raise RuntimeError('A sealed native input changed')
    if json.loads((root/'native_candidate.json').read_text())['selected']!='pixels_s11':raise ValueError('Candidate differs from source-only qualification')
    ck=torch.load(root/'pixels_s11.pt',map_location='cuda',weights_only=True)
    model=Innovation(ck['mode']).cuda().eval();model.load_state_dict(ck['model'])
    bank={}
    for mode in ('geometry','free'):
        bank[mode]=[]
        for seed in [11,22,33]:
            h=torch.load(root/'heads'/f'{mode}_{seed}.pt',map_location='cuda',weights_only=True)
            net=Head(mode).cuda().eval();net.load_state_dict(h['weights']);bank[mode].append((net,h['threshold']))
    return spec,model,bank


def timer():torch.cuda.synchronize();return perf_counter()


def parity(chosen,reference):
    cuts=chosen['cuts'];bcuts=reference['cuts'];m=min(len(cuts),len(bcuts))
    same=np.flatnonzero(cuts[:m]!=bcuts[:m]);aligned=m if len(same)==0 else int(same[0]);p=chosen['plans'];base=reference['plans']
    if not np.array_equal(p[0],base[0]):raise ValueError('Initial genuine public motor proposal disagrees bit-for-bit.')
    if aligned:
        n=min(len(chosen['action']),len(reference['action']))
        if aligned<m:n=min(n,int(min(cuts[aligned],bcuts[aligned])))
        max_q=float(np.max(np.abs(chosen['q'][:n]-reference['q'][:n]))) if n else 0.
    else:n=0;max_q=0.
    exact_plan=bool(np.array_equal(p[:aligned],base[:aligned]))
    return dict(first_plan_byte_identical=True,first_divergent_call_index=None if aligned==len(cuts)==len(bcuts) else aligned,
                common_launch_prefix=aligned,common_applied_prefix_steps=n if exact_plan else 0,max_q_difference_before_clock_divergence=max_q,
                common_cut_plans_bit_identical=exact_plan,entire_trajectory_same=bool(np.array_equal(cuts,bcuts) and np.array_equal(chosen['action'],reference['action']) and np.array_equal(chosen['q'],reference['q'])))


def elapsed(start):return (timer()-start)*1000


@torch.inference_mode()
def run(root,official,sock,port):
    spec,model,bank=check_inputs(root);assets=AnchorAssets();parent=CachedTeacher(assets);out=root/'native';out.mkdir(exist_ok=True)
    logs=root/'logs';logs.mkdir(exist_ok=True);engines=[]
    try:
        modes=spec['modes']
        for j in range(3):engines.append(Sim(port=port+j,server=str(official/'code/sim_server.py'),log=str(logs/f'engine{j}.log')))
        with Client(sock,family='AF_UNIX') as connection:
            for task in spec['tasks']:
                start=spec['init'];prefix=f't{task:02d}_i{start:02d}'
                for j,mode in enumerate(modes):
                    key=prefix+'_'+mode;dest=out/(key+'.npz');receipt=out/(key+'.json')
                    if dest.exists() and receipt.exists() and json.loads(receipt.read_text())['sha256']==digest(dest):continue
                    engine=engines[j];obs=engine.fresh_reset('10',task,start)
                    sim_hash=engine.fingerprint();image_hash=sha256(obs['img'].tobytes()+obs['wrist'].tobytes()+obs['state'].tobytes()).hexdigest()
                    with np.load(root/'reference'/(key+'.npz')) as f:
                        baseline={k:f[k].copy() for k in ['sim_digest','camera_digest','plans','cuts','q','action','steps','success']}
                    if sim_hash!=str(baseline['sim_digest']) or image_hash!=str(baseline['camera_digest']):raise ValueError('Native state/camera differs from matching dense reference '+key)
                    tid=assets.task_id(obs['task']);parent.words.pop(tid,None)
                    raw=[];starts=[];plans=[];actions=[];qs=[];clocks=[];times=[];latents=[];samples=[];wrist=[];stamps=[]
                    schedule=Scheduler(mode,bank.get(mode,[]));prev=np.zeros(7,np.float32);bridge=None
                    for t in range(obs['max_steps']):
                        raw.append(obs['img'].copy())
                        if t%12==0:samples.append(obs['img'][::2,::2].copy());wrist.append(obs['wrist'][::2,::2].copy());stamps.append(t)
                        begin=timer()
                        if mode=='fixed8':z=torch.zeros(256,device='cuda')
                        else:
                            if bridge is None:bridge=InnovationStream(parent,tid,'pixels_s11',model)
                            z=bridge.observe(obs['img'])
                        tcam=elapsed(begin);before=timer()
                        launch,margin=schedule.tick(t,z,obs['state'],prev);thead=elapsed(before);trpc=0.
                        if launch:
                            rng=int.from_bytes(sha256(f'fclock/{task}/{start}/{len(starts)}'.encode()).digest()[:8],'little')
                            starts.append(t);rhs=timer()
                            connection.send(dict(img=obs['img'],wrist=obs['wrist'],state=obs['state'],task=obs['task'],seed=rng))
                            proposal=connection.recv();trpc=elapsed(rhs)
                            if proposal.shape!=(10,7) or not np.isfinite(proposal).all():raise RuntimeError('Invalid released-motor action chunk')
                            plans.append(proposal)
                        age=t-starts[-1]
                        if not 0<=age<10:raise RuntimeError('Planner failed to supply this command')
                        prev=plans[-1][age].copy();actions.append(prev);qs.append(obs['state'].copy());clocks.append(margin);latents.append(z)
                        sim_start=timer();v=engine.step(prev);tsim=elapsed(sim_start);obs.update(v)
                        times.append([tcam,thead,trpc,tsim,elapsed(begin)])
                        if v['done']:break
                    n=len(actions);cuts=np.array(starts)
                    for b in range(n//16):
                        block=cuts[(cuts>=16*b)&(cuts<16*b+16)]-16*b
                        if len(block)!=2 or block[0]!=0 or block[1] not in range(6,11):raise RuntimeError('Planner budget failed')
                    samples.append(obs['img'][::2,::2].copy());wrist.append(obs['wrist'][::2,::2].copy());stamps.append(n)
                    result=dict(cuts=cuts,plans=np.stack(plans),q=np.stack(qs),action=np.stack(actions),decision=np.array(clocks),rgb=np.stack(samples),wrist=np.stack(wrist),frame_times=stamps,
                                timing=np.array(times),success=bool(obs['success']),steps=n,sim_sha=sim_hash,camera_sha=image_hash,z=torch.stack(latents).cpu().half().numpy())
                    agreement=parity(result,baseline)
                    if mode=='fixed8':
                        agreement['fixed8_reproduced']=bool(agreement['entire_trajectory_same'] and bool(obs['success'])==bool(baseline['success']))
                    # Repeat dense encoding on exactly the camera observations the candidate visited.
                    # This diagnostic runs after the last live command; it is excluded from candidate wall time.
                    shadow=[];dense_times=[];matched=[];shadow_score=[]
                    if mode!='fixed8':
                        st=assets.state(tid);reference_clock=Scheduler(mode,bank[mode]);last=np.zeros(7,np.float32)
                        for tick,img in enumerate(raw):
                            begin=timer();original=st.observe(assets.vision_batch([img])[0]);ms_cam=elapsed(begin)
                            sec=timer();cut,val=reference_clock.tick(tick,original,qs[tick],last);ms_head=elapsed(sec)
                            last=actions[tick];shadow.append(original);dense_times.append([ms_cam,ms_head]);shadow_score.append(val)
                            if cut:matched.append(tick)
                        yy=torch.stack(shadow);zz=torch.stack(latents)
                        result.update(shadow_z=yy.cpu().half().numpy(),shadow_timing=np.array(dense_times),shadow_cuts=matched,shadow_scores=shadow_score)
                        agreement.update(shadow_dense_state_mae=float((yy-zz).abs().mean()),shadow_dense_state_cosine=float(torch.nn.functional.cosine_similarity(yy,zz).mean()))
                    temp=dest.with_suffix('.part')
                    with temp.open('wb') as f:np.savez_compressed(f,**result)
                    temp.replace(dest);atomic(receipt,dict(task=task,init=start,mode=mode,success=bool(obs['success']),reference_success=bool(baseline['success']),
                                calls=len(cuts),reference_calls=len(baseline['cuts']),steps=n,reference_steps=int(baseline['steps']),parity=agreement,sha256=digest(dest),hardware=torch.cuda.get_device_name(0)))
                    print('native fast camera',key,bool(obs['success']),n,len(cuts),flush=True)
            connection.send(None)
    finally:
        for engine in engines:engine.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('official',type=Path);p.add_argument('socket');p.add_argument('--port',type=int,default=17980)
    a=p.parse_args();run(a.root,a.official,a.socket,a.port)

