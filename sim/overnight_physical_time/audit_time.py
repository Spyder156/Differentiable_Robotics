"""Isolate invented curvature on the same archived observations before and after startup."""
import collections,json,sys,time
from pathlib import Path
import numpy as np
import torch
from joint import JointActor
from paths import PhysicalActor,physical_bend
from protocol_time import sha

R=Path('/workspace/physical_time')
def write(p,x):
    tmp=p.with_suffix('.part');tmp.write_text(json.dumps(x,indent=1,allow_nan=False)+'\n');tmp.replace(p)

def stat(vals):
    vals=np.asarray(vals,dtype=float)
    return dict(n=int(len(vals)),mean=float(vals.mean()),median=float(np.median(vals)),q10_q90=np.quantile(vals,[.1,.9]).tolist(),over_half=float(np.mean(vals>.5)))

def assemble():
    rows=[]
    with np.load(R/'inputs/text_clip.npz') as f:langs=(f['tokens']*f['mask'][...,None]).sum(1)/f['mask'].sum(1)[:,None]
    for p in sorted((R/'legacy_tapes/native/fixed_11_fixed').glob('*.npz')):
        with np.load(p) as f:
            z=f['z'].astype('f');q=f['q'];a=f['a'];g=langs[int(f['task_index'])].astype('f')
            prev=np.concatenate([np.zeros((1,7),'f'),a[:-1]])
            for t in (0,2,4,8,12,24,48,96,144):
                if t>=len(z):continue
                ix=np.maximum(0,t+np.arange(-9,1));rows.append((p.stem,t,z[ix],q[ix],prev[ix],ix,g))
    assert len({row[0] for row in rows})==80
    return rows

def turn(e):
    u=torch.nn.functional.normalize((e[:,-2]-e[:,-3]).float(),dim=-1,eps=1e-5)
    v=torch.nn.functional.normalize((e[:,-1]-e[:,-2]).float(),dim=-1,eps=1e-5)
    return .5*(v-u).norm(dim=-1)

@torch.inference_mode()
def old_case(net,rows):
    vals=collections.defaultdict(list)
    for b in range(0,len(rows),36):
        chunk=rows[b:b+36];z,q,a,t,lang=[torch.as_tensor(np.stack([r[k] for r in chunk]),device='cuda').float() for k in range(2,7)]
        for version in ('natural','identical_everything','stationary_advancing','zero_slot_only','natural_no_slot','stationary_advancing_no_slot'):
            Z,Q,A,T=z,q,a,t
            if version in ('identical_everything','stationary_advancing','stationary_advancing_no_slot'):Z,Q,A=[u[:,-1:].expand_as(u) for u in (Z,Q,A)]
            if version=='identical_everything':T=T[:,-1:].expand_as(T)
            if version=='zero_slot_only': # Identical clocks and contents; delete the sole ordinal term at unchanged trained weights.
                Z,Q,A,T=[u[:,-1:].expand_as(u) for u in (Z,Q,A,T)]
            old=net.pos.detach().clone()
            if version=='zero_slot_only' or version.endswith('_no_slot'):net.pos.zero_()
            with torch.autocast('cuda',torch.bfloat16):
                paths=[]
                for j in range(3):
                    m,e=net.observe(Z[:,j:j+8],Q[:,j:j+8],A[:,j:j+8],T[:,j:j+8],lang)
                    paths.append(e[:,-1])
                inside=turn(e);online=turn(torch.stack(paths,1))
            if version=='zero_slot_only' or version.endswith('_no_slot'):net.pos.copy_(old)
            for i,rr in enumerate(chunk):
                tick=rr[1];bucket="t0" if tick==0 else "warmup" if tick<8 else "mature"
                vals[f'{version}/{bucket}/within'].append(float(inside[i]))
                vals[f'{version}/{bucket}/emitted'].append(float(online[i]))
    return {k:stat(v) for k,v in vals.items()}

@torch.inference_mode()
def invariants(net,rows):
    net.eval()
    # Dense prefix with six distinct times allows interior aliases without loss of actual past information.
    sample=[r for r in rows if r[1]>=12][:32]
    z,q,a,t,lang=[torch.as_tensor(np.stack([r[k] for r in sample]),device='cuda').float() for k in range(2,7)]
    z,q,a,t=(f[:,-6:] for f in (z,q,a,t));t=t*.05
    def forward(Z,Q,A,T):
        m,e,p,b,v=net.encode(Z,Q,A,T,lang);u=net.decode(m,p);return e,b,u,net.clock(m,b,v),v
    def delta(x,y):return float((x-y).abs().max())
    base=forward(z,q,a,t)
    dup=torch.tensor([0,0,1,2,2,3,4,5,5],device='cuda');copy=forward(z[:,dup],q[:,dup],a[:,dup],t[:,dup])
    static=forward(z[:,:1].expand_as(z),q[:,:1].expand_as(q),a[:,:1].expand_as(a),t)
    same=forward(z[:,:1].expand_as(z),q[:,:1].expand_as(q),a[:,:1].expand_as(a),t[:,:1].expand_as(t))
    def stopped(direction):
        return float(direction[1].abs().max())
    nonuniform=t[:,:1]+(t-t[:,:1]).square()*6.2
    changed=forward(z,q,a,nonuniform)
    plateau=[u.clone() for u in (z,q,a)]
    for u in plateau:u[:,-3:]=u[:,-3:-2].expand_as(u[:,-3:]).clone()
    pt=forward(*plateau,t)
    c=forward(z[:,:4],q[:,:4],a[:,:4],t[:,:4])
    zl=z.clone();zl[:,4:]=torch.flip(zl[:,4:],[0])*10
    d=forward(zl[:,:4],q[:,:4],a[:,:4],t[:,:4])
    # Separate revisit versus causal-emission: whole observed prefix can change earlier token on later observations.
    present=base[0][:,-3];earlier=c[0][:,-1]
    if net.variant in ("elapsed_turn","ordinal_seconds_turn"):
        aliases=dup[-8:].tolist()
        corresponding=[aliases.index(i) for i in range(6)]
        alias_error=delta(base[0],copy[0][:,corresponding])
    else:alias_error=delta(base[0],copy[0])
    out=dict(interior_and_edge_alias_full_state_max=alias_error,alias_cut_max=delta(base[1],copy[1]),alias_motor_max=delta(base[2],copy[2]),
             alias_hazard_max=delta(base[3],copy[3]),same_time_stationary_bend_max=stopped(same),local_stationary_tail_after_movement_bend_median=float(pt[1].median()),advancing_stationary_bend_max=stopped(static),
             stationary_advancing_time_vs_same_timestamp_motor_max=delta(static[2],same[2]),stopped_false_geometry_valid=int(same[4].sum()),advancing_static_state_span=delta(static[0][:,0],static[0][:,-1]),
             genuine_path_median=float(base[1].median()),nonuniform_seconds_motor_max=delta(base[2],changed[2]),nonuniform_seconds_cut_max=delta(base[1],changed[1]),
             future_corruption_cannot_reach_prior_prediction_max=delta(c[2],d[2]),historical_revision_median_l2=float((present-earlier).norm(dim=-1).median()),
             observed_timestamps=t.shape[1],samples=len(z))
    if net.variant.startswith("physical") or net.variant=="emitted_turn":
        assert out['interior_and_edge_alias_full_state_max']<1e-4 and out['alias_motor_max']<1e-4 and out['alias_cut_max']<1e-5,out
        assert out['same_time_stationary_bend_max']==0 and out['advancing_stationary_bend_max']<1e-6,out
        assert out['future_corruption_cannot_reach_prior_prediction_max']==0 and out['genuine_path_median']>.001,out
    return out

def main():
    import fcntl
    job=(R/"audit_process.lock").open("a");fcntl.flock(job.fileno(),fcntl.LOCK_EX)
    if (R/"audit.complete").is_file():return
    torch.set_num_threads(2);torch.set_float32_matmul_precision('highest')
    dest=R/'audits';dest.mkdir(exist_ok=True);rows=assemble()
    meta=dict(n=len(rows),starts=80,landmarks=[0,2,4,8,12,24,48,96,144],mature='tick >=8',input_sha256={p.name:sha(p) for p in sorted((R/'legacy_tapes/native/fixed_11_fixed').glob('*.npz'))})
    write(dest/'coverage.json',meta)
    for src,folder in ((R/'legacy','original'),(R/'legacy_tapes/seconds','original_seconds')):
        for p in sorted((src/'models').glob('*.pt')):
            tag=p.stem;out=dest/(folder+'_'+tag+'.json')
            if out.exists():continue
            d=torch.load(p,map_location='cpu',weights_only=True);net=JointActor(d['method'],demo_hz=10. if folder.endswith('seconds') else 20.).cuda().eval();net.load_state_dict(d['state'])
            vals=old_case(net,rows);write(out,dict(mode=tag,weight=sha(p),case_clock="Original trained motor input tick units for its true source-native replay. Identical, constant-while-clock-advances, and ordinal-zero counterfactuals share endpoint observation per query.",contrast=vals))
            print(folder,tag,vals['identical_everything/t0/within']['median'],vals['natural/mature/within']['median'],vals['natural/mature/emitted']['median'],flush=True)
    (R/'old_audit.complete').touch()
    done=set()
    while len(done)<18:
        for pt in sorted((R/'models').glob('*.pt')):
            if pt.stem in done or not (R/'locks'/(pt.stem+'.json')).exists():continue
            ck=torch.load(pt,map_location='cpu',weights_only=True);net=PhysicalActor(ck['variant']).cuda().eval();net.load_state_dict(ck['state']);out=invariants(net,rows)
            write(dest/(pt.stem+'.json'),dict(weight=sha(pt),checks=out));done.add(pt.stem);print(pt.stem,out,flush=True)
        if len(done)<18:time.sleep(20)
    (R/'audit.complete').touch()
if __name__=='__main__':main()
