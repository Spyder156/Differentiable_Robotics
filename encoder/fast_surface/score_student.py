"""Transplant compact states into the original frozen pi0.5 stopping ensembles."""
import argparse
import json
import numpy as np
import torch
from student import DATA,ROOT,MODES,SEEDS,SmallSurface,digest
from train_student import data_for,language,now,save,split,states
from sparse import sparse_sequence
from native_anchor import AnchorAssets
from fit import Head,choice

STRIDES=(4,8,16,32,64)
FOUND=ROOT/'foundation'


def heads():
    lock=json.loads((FOUND/'heads/lock.json').read_text());out={}
    for mode in ('geometry','free'):
        bank=[]
        for seed in SEEDS:
            p=FOUND/'heads'/f'{mode}_{seed}.pt'
            if digest(p)!=lock['heads'][p.name]['sha256']:raise ValueError(p.name)
            c=torch.load(p,weights_only=True,map_location='cuda')
            net=Head(mode).cuda().eval();net.load_state_dict(c['weights']);bank.append((net,float(c['threshold'])))
        out[mode]=bank
    return out


def load_model(name,freeze):
    path=ROOT/'models'/f'{name}.pt'
    if digest(path)!=freeze['models'][path.name]:raise RuntimeError(name)
    ck=torch.load(path,weights_only=True,map_location='cuda')
    net=SmallSurface(ck['mode']).cuda().eval();net.load_state_dict(ck['model']);return net


@torch.inference_mode()
def assemble(episodes,program,zn):
    scene=[];q=[];a=[];ids=[]
    for e,y in zip(episodes,zn):
        n=len(y);prev=torch.cat((torch.zeros_like(e['a'][:1]),e['a'][:-1]),dim=0)
        origins=np.arange(0,n-15,16) if program is None else np.array(sorted(program.get(e['id'],[])),dtype=int)
        if not len(origins):continue
        index=(torch.as_tensor(origins,device=y.device)[:,None]+torch.arange(-15,16,device=y.device)).clamp_min(0)
        scene.append(y[index]);q.append(e['q'][index]);a.append(prev[index]);ids.extend((e['task'],e['id'],int(t)) for t in origins)
    return torch.cat(scene),torch.cat(q),torch.cat(a),np.asarray(ids,dtype=int)


@torch.inference_mode()
def choices(bank,z,q,a):
    output={}
    for mode,nets in bank.items():
        selected=[];raw=[]
        for s in range(0,len(z),160):
            inp=(z[s:s+160],q[s:s+160],a[s:s+160])
            log=torch.stack([net.logits(*inp)-threshold for net,threshold in nets]).mean(0)
            selected.append(choice(log).cpu().numpy());raw.append(log.cpu().numpy())
        output[mode]=(np.concatenate(selected),np.concatenate(raw))
    return output


def summarize(actual,reference,task,log=None,ref_log=None):
    actual=np.asarray(actual);reference=np.asarray(reference)
    count=np.bincount(actual,minlength=5);tcount=np.bincount(reference,minlength=5)
    chance=float(np.dot(count/count.sum(),tcount/tcount.sum()));exact=float(np.mean(actual==reference))
    groups=np.unique(task);group=np.array([np.mean(actual[task==g]==reference[task==g]) for g in groups])
    draws=np.random.default_rng(3980).choice(group,size=(5000,len(group)),replace=True).mean(1)
    out=dict(exact=exact,marginal_chance=chance,kappa=(exact-chance)/max(1-chance,1e-9),
             reference_majority=float(tcount.max()/tcount.sum()),n=len(actual),per_phase=count.tolist(),
             reference_phase=tcount.tolist(),mean_abs_ticks=float(np.abs(actual-reference).mean()),
             macro=float(group.mean()),group95=np.percentile(draws,[2.5,97.5]).tolist())
    if log is not None:out['causal_margin_mae']=float(abs(log-ref_log).mean())
    return out


def official_windows(phase):
    key='calibration' if phase=='validation' else 'test'
    protocol=json.loads((FOUND/'protocol.json').read_text());rows=[r for r in protocol['windows'] if r['split']==key]
    program={};costs={};source=DATA/'foundation_clock/windows'
    for row in rows:
        eid,origin=row['episode'],row['frame']
        with np.load(FOUND/'costs'/(row['name']+'.npz')) as f:costs[(eid,origin)]=f['cost'].copy()
        if digest(source/(row['name']+'.npz'))!=row['sha256']:raise RuntimeError('Changed source exposure')
        program.setdefault(eid,[]).append(origin)
    return program,costs


def state_metrics(e,y,std):
    ref=e['z'];err=(y-ref)/std
    truth=ref[1:]-ref[:-1];d=y[1:]-y[:-1]
    return dict(episode=e['id'],task=e['task'],frames=len(y),standardized_mae=float(err.abs().mean()),raw_mae=float((y-ref).abs().mean()),
                cosine=float(torch.nn.functional.cosine_similarity(y,ref).mean()),
                derivative_error_relative=float((truth-d).abs().mean()/truth.abs().mean().clamp_min(.001)),
                centered_motion_error=float(((y-y.mean(0))-(ref-ref.mean(0))).abs().mean()/(ref-ref.mean(0)).abs().mean().clamp_min(.001)))


def source_candidate():
    out=ROOT/'validation';base=json.loads((out/'teacher.json').read_text());speed=json.loads((ROOT/'timing/summary.json').read_text())
    eligible=[];audit={}
    for n in ('semantic_motion_s11','start_anchor_s11'):
        r=json.loads((out/f'{n}.json').read_text());metrics={}
        for m in ['geometry','free']:
            v=r['official'][m];metrics[m]=[v['exact'],v['motor_cost']-base['official'][m]['motor_cost']]
        speedup=speed['serial']['teacher']['ms_per_control']/speed['serial'][n]['ms_per_control']
        passed=speedup>=2 and all(v[0]>=.80 and v[1]<=.003 for v in metrics.values())
        audit[n]=dict(held_source_cost_and_agreement=metrics,speedup=speedup,eligible=passed)
        if passed:eligible.append((np.mean([r['official'][m]['motor_cost'] for m in metrics]),speed['serial'][n]['ms_per_control'],n))
    candidate=min(eligible)[2] if eligible else None
    save(ROOT/'native_candidate.json',dict(utc=now(),candidate=candidate,audit=audit,thresholds='Both heads >=80% exact, each cost excess <=.003, speedup >=2, validation only',
                                          validation_models={n:digest(out/f'{n}.json') for n in ['teacher',*audit]},timing=digest(ROOT/'timing/summary.json')))
    print('locked native candidate',candidate,audit,flush=True)


def evaluate(phase):
    if phase=='unseen' and not (ROOT/'native_candidate.json').exists():raise RuntimeError('Lock the validation-only candidate first')
    freeze=json.loads((ROOT/'freeze.json').read_text());rows=split()[phase];episodes=data_for(rows);bank=heads();words=language()
    refs=[e['z'] for e in episodes];assets=AnchorAssets(load_vision=False)
    std=load_model('semantic_motion_s11',freeze).std
    out=ROOT/phase;out.mkdir(exist_ok=True);prog,costs=official_windows(phase)
    rz,rq,ra,info=assemble(episodes,None,refs);refchoice=choices(bank,rz,rq,ra)
    oz,oq,oa,oi=assemble(episodes,prog,refs);gold=choices(bank,oz,oq,oa)
    cost=np.stack([costs[(int(e),int(t))] for _,e,t in oi]);ix=np.arange(len(oi))
    names=['teacher','start_only']+[f'sparse{s}' for s in STRIDES]+[f'{m}_s{s}' for m in MODES for s in SEEDS]
    for name in names:
        path=out/f'{name}.json'
        if path.exists():continue
        action=None
        if name=='teacher':zs=refs
        elif name=='start_only':zs=[e['z'][0:1].expand_as(e['z']) for e in episodes]
        elif name.startswith('sparse'):
            stride=int(name[6:]);zs=[sparse_sequence(assets,e,stride) for e in episodes]
        else:
            net=load_model(name,freeze);pred=[states(net,e,words) for e in episodes];zs=[v[0] for v in pred]
            if net.mode!='latent_only':
                with np.load(DATA/'tokenizer5/tok7_lang_fixed10/norm.npz') as f:
                    mu=torch.as_tensor(f['a_mean'],device='cuda');sd=torch.as_tensor(f['a_std'],device='cuda')
                action=float(torch.cat([(v[1]-(e['a']-mu)/sd).abs() for v,e in zip(pred,episodes)]).mean())
        state_rows=[state_metrics(e,z,std) for e,z in zip(episodes,zs)];total=sum(r['frames'] for r in state_rows)
        sm={k:sum(r[k]*r['frames'] for r in state_rows)/total for k in ['standardized_mae','raw_mae','cosine','derivative_error_relative','centered_motion_error']}
        zz,_,_,check=assemble(episodes,None,zs);za,_,_,oi2=assemble(episodes,prog,zs)
        if not np.array_equal(info,check) or not np.array_equal(oi,oi2):raise RuntimeError('Episode order changed')
        b=choices(bank,zz,rq,ra);off=choices(bank,za,oq,oa);alls={};official={};choices_payload={}
        for m in bank:
            actual,logs=b[m];ref,lref=refchoice[m];alls[m]=summarize(actual,ref,info[:,0],logs,lref)
            second,logs=off[m];teacher,reference=gold[m];official[m]=summarize(second,teacher,oi[:,0],logs,reference)
            delta=cost[ix,second]-cost[ix,teacher];grp=np.array([delta[oi[:,0]==g].mean() for g in np.unique(oi[:,0])])
            boot=np.random.default_rng(23051).choice(grp,size=(6000,len(grp))).mean(1)
            official[m].update(motor_cost=float(cost[ix,second].mean()),teacher_motor_cost=float(cost[ix,teacher].mean()),fixed8=float(cost[:,2].mean()),
                               cost_macro_minus_teacher=float(grp.mean()),cost_delta95=np.percentile(boot,[2.5,97.5]).tolist())
            choices_payload[m]=actual.astype(np.int8)+6;choices_payload['official_'+m]=second.astype(np.int8)+6
        np.savez_compressed(out/f'{name}.npz',info=info,official_info=oi,**choices_payload)
        save(path,dict(state=sm,episodes=state_rows,diagnostic_motor_mae=action,all_blocks=alls,official=official))
        print('fast surface',phase,name,'state MAE',round(sm['standardized_mae'],3),'all-block exact',*[round(alls[m]['exact'],3) for m in bank],flush=True)
    save(out/'complete.json',dict(utc=now(),files={n:digest(out/f'{n}.json') for n in names},episodes=len(episodes),frames=sum(len(e['z']) for e in episodes),blocks=len(info),official=len(oi)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['validation','unseen','candidate']);args=p.parse_args()
    if args.phase=='candidate':source_candidate()
    else:evaluate(args.phase)

