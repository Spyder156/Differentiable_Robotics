"""Source-only physical supervision positive control. No native test outcomes enter model choice."""
from pathlib import Path
import json,sys
import numpy as np
import torch
from adaptive import nearby
from protocol import save,sha
from supervised_pose import Coordinates


def data(source,rows):
    zs=[];qs=[]
    for r in rows:
        assert r['suite'] in ('spatial','goal','object')
        with np.load(source/'counterfactual/features'/(r['key']+'.npz')) as f:
            z=np.concatenate([f['hist'][-1:].reshape(1,-1),f['future'].reshape(14,-1)]).astype('f');q=f['q'][:,[3,7]].reshape(14,8)
        with np.load(source/'counterfactual/scenes'/(r['key']+'.npz')) as f:q=np.concatenate([f['history_q'][-1:],q])
        q=np.c_[q[:,:3],np.abs(q[:,6]-q[:,7])]*1000
        zs.append(z);qs.append(q)
    return np.stack(zs),np.stack(qs)


def solve(x,y,alpha):
    G=x.T.astype('d')@x;s=np.trace(G)/len(G);return np.linalg.solve(G+alpha*s*np.eye(len(G)),x.T.astype('d')@y).astype('f')


def score(pred,truth):
    d=pred[:,:,None]-pred[:,None,:]-(truth[:,:,None]-truth[:,None,:]);i,j=np.triu_indices(d.shape[1],1);v=d[:,i,j]
    ee=np.linalg.norm(v[:,:,:3],axis=-1);jaw=np.abs(v[:,:,3]);return dict(mean_square=float(np.mean(v**2)),ee_mm=float(ee.mean()),jaw_mm=float(jaw.mean()),both5=float(np.mean((ee<=5)&(jaw<=5))))


def main(hdd):
    root=hdd/'dec28_servo';out=root/'supervised_pose';out.mkdir(exist_ok=True);source=hdd/'dec28_straight'
    # Register before model selection or independent endpoints. Primary interim outcomes had been observed.
    main_spec=json.loads((root/'adaptive/protocol.json').read_text());base=[r for r in main_spec['cases'] if r['panel']=='independent' and r['plant']=='normal'];old=np.load(root/'adaptive/prefix_commands.npz')
    cases=[];pre={}
    for s in base:
        key=f'fresh_{s["suite"]}_t{s["task"]:02d}_i22';pre[key]=old[s['key']];cases.append({**s,'key':key,'panel':'fresh','init':22})
    np.savez(out/'prefix_commands.npz',**pre)
    config=dict(arms=['raw_metric','raw_direct','pose_servo','hold','oracle'],cases=cases,source='240 source and 60 disjoint validation native states, seven physical alternatives per state. Each gold annotation is parallel to real source images only. Training uses measured XYZ and jaw displacement in mm for all unordered pairs of 15 native images of one source state. Fit ridge or nonlinear camera coordinates; select by source validation pair-displacement MSE. Source endpoints also supply local action kinematics and open/closed jaw response. Choose source-neighbor count by held source validation kinematic-error MSE.',
        live='Robot gets current and target exterior RGB, its previous issued command and remaining action count. No joint angles, teacher command, target coordinates, hidden action-response simulation, or task name. Reach eligibility in 16 controls, common 5 mm XYZ and jaw tests. Baselines on the identical fresh starts: raw motor-calibrated planner, separately trained action-only direct inverse, stationary open and demonstrated oracle.',
        gating='Run the physical panel only if learned source-validation pair displacement MSE is smaller than predicting no movement, and there is time on A after primary and adaptive lanes. All 16 task IDs share the new init 22. Five target sequences and both physical errors scored for each. Retrospective design motivation after initial data from other starts; no outcomes at init 22 are used to choose models.',prefix_sha=sha(out/'prefix_commands.npz'),original_runtime=sha(root/'launch.json'),source_code=sha(Path(__file__)),controller=sha(Path(__file__).with_name('supervised_pose.py')))
    f=out/'protocol.json'
    if f.exists():assert json.loads(f.read_text())==config
    else:save(f,config)
    if (out/'fit.json').exists():raise FileExistsError('Source fit exists')
    rr=json.loads((source/'counterfactual/protocol.json').read_text())['rows'];z,q=data(source,[r for r in rr if r['split']=='train']);v,w=data(source,[r for r in rr if r['split']=='validation']);assert len(z)==240 and len(v)==60
    mu=z.mean((0,1));sd=1/z.std((0,1)).clip(.025);x=(z-mu)*sd;vx=(v-mu)*sd
    dx=x-x.mean(1,keepdims=True);dq=q-q.mean(1,keepdims=True);scale=np.sqrt((dq**2).mean((0,1))).clip(.7);y=dq/scale
    records={};best=1e20;lin=None
    for a in (.001,.01,.1,1,10.):
        B=solve(dx.reshape(-1,544),y.reshape(-1,4),a);s=score((vx@B)*scale,w);records['ridge_'+str(a)]=s
        if s['mean_square']<best:best=s['mean_square'];lin=B.copy()
    torch.manual_seed(873);model=Coordinates();opt=torch.optim.AdamW(model.parameters(),lr=.0007);xt=torch.from_numpy(x);yt=torch.from_numpy(y);vt=torch.from_numpy(vx)
    best_neural=1e20;state=None
    for step in range(750):
        ix=torch.randint(len(x),(16,));pred=model(xt[ix]);loss=(pred-pred.mean(1,keepdim=True)-yt[ix]).square().mean();opt.zero_grad();loss.backward();opt.step()
        if (step+1)%30==0:
            with torch.no_grad():s=score(model(vt).numpy()*scale,w)
            if s['mean_square']<best_neural:best_neural=s['mean_square'];state={k:t.clone() for k,t in model.state_dict().items()};records['neural']={**s,'step':step+1}
    torch.save(state,out/'coordinate_net.pt');kind='neural' if best_neural<best else 'ridge';null=score(np.zeros_like(w),w);qualified=min(best,best_neural)<null['mean_square']
    effects=lambda q:np.stack([q[:,1::2]-q[:,:1],q[:,2::2]-q[:,1::2]],axis=2)
    ef=effects(q);ve=effects(w);ks=(4,16,64,240);losses=[float(np.mean((np.stack([ef[nearby(row,z[:,0],sd,k)].mean(0) for row in v[:,0]])[:,:,:,:3]-ve[:,:,:,:3])**2)) for k in ks];k=ks[int(np.argmin(losses))]
    # Absolute finger separation only, calibrated from visually corresponding source images. Compute 4-tick group-specific mechanical convergence.
    j=q[:,:,3];ab=solve((z-z.mean((0,1))).reshape(-1,544),(j-j.mean()).flatten(),.03);bias=float(j.mean()-mu@ab);coeff=[]
    prev=np.stack([np.broadcast_to(j[:,:1],j[:,1::2].shape),j[:,1::2]],axis=-1);end=j[:,1:].reshape(-1,7,2)
    for close in [False,True]:
        ix=(np.arange(7)==1)==close;a=prev[:,ix].flatten();b=end[:,ix].flatten();X=np.c_[a,np.ones_like(a)];beta=np.linalg.lstsq(X,b,rcond=None)[0];coeff.append(beta)
    np.savez(out/'pose.npz',starts=z[:,0],effects=ef,vision_mean=mu,vision_inverse_sd=sd,lin=lin,q_scale=scale,kind=np.array(kind),jaw_slope=ab,jaw_bias=bias,jaw_coeff=np.asarray(coeff,'f'),jaw_bounds=[max(0.,float(j.min())),float(j.max())],neighbors=k)
    save(out/'fit.json',dict(kind=kind,source_validation=records,zero_displacement=null,qualified=bool(qualified),kinematic_neighborhoods=ks,kinematic_errors=losses,selected_k=k,
            source_states=len(z),validation_states=len(v),pairs_per_native_start=105,absolute_jaw_validation_mm=float(np.abs(v@ab+bias-w[:,:,3]).mean()),jaw_coefficient=np.asarray(coeff).tolist(),
            model_sha=sha(out/'pose.npz'),net_sha=sha(out/'coordinate_net.pt'),protocol_sha=sha(f)))


if __name__=='__main__':torch.set_num_threads(2);main(Path(sys.argv[1]))
