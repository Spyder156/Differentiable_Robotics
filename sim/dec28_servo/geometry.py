"""Inspect frozen embedding paths and changes in real goal distance on identical native control edges."""
import argparse,io,json,time
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
from protocol import ARMS,FAMILIES,sha,save


def register(root):
    out=root/'geometry';out.mkdir(exist_ok=True);c=json.loads((root/'protocol.json').read_text())['cases']
    chosen=[('90',10,26),('90',46,43),('90',77,26),('90',83,43),('10',0,43),('10',3,26),('10',6,43),('10',9,26)]
    ids=[next(r['key'] for r in c if (r['suite'],r['task'],r['init'])==t) for t in chosen]
    d=dict(selected_native_starts=ids,source_basis='Fit three display coordinates by PCA of within-source-state four/eight-tick changes, separately for raw and straight camera and zero-or-action-metric transforms. Full coordinates, never three displayed axes, are used for diagnostics.',
      comparison='Identical original camera images, controls and targets. Collapse all identical prefix-action chains within a scene and goal. Compare whether visual distance decreases when combined true XYZ/jaw distance falls; report additionally all edge Spearman correlations and at actual shared-prefix policy forks whether the realized visual-distance ordering agrees with the physical ordering. Physical increases and decreases smaller than .25 mm are excluded from direction scoring, physical pairs closer than .5 mm excluded from ordering. Equal task weight and task-cluster paired bootstrap. Direction is an after-action diagnostic, unavailable to the controller before acting.',
      scope='Fixed eight task IDs across both primary cohorts, no efficacy reselection. Identical image precision to original online controllers: singleton BF16 DINO, half-rounded PCA cells, float32 source-fitted projections. Figure paths start at zero per native trajectory and retain source-only scales.',code=sha(Path(__file__)),parent=sha(root/'launch.json'))
    p=out/'protocol.json'
    if p.exists():assert json.loads(p.read_text())==d
    else:save(p,d)


def bundle(root):
    out=root/'geometry';ids=json.loads((out/'protocol.json').read_text())['selected_native_starts'];images={};index={}
    import hashlib
    def key(im):
        h=hashlib.sha256(np.ascontiguousarray(im).tobytes()).hexdigest()
        if h not in images:images[h]=im.copy()
        return h
    for name in ids:
        with np.load(root/'native'/(name+'.npz')) as f:
            cams=f['rgb'];grgb=f['goal_rgb'];index[name]=dict(rows=[[[key(im) for im in trace] for trace in scene] for scene in cams],goals=[key(i[-1]) for i in grgb])
    keys=sorted(images);np.savez_compressed(out/'pixels.npz',ids=np.array(keys),rgb=np.stack([images[k]for k in keys]));save(out/'index.json',index)


def inference(root, dino):
    import torch
    from native import Vision
    vision=Vision(root,dino);torch.set_num_threads(1);out=root/'geometry'
    with np.load(out/'pixels.npz') as f:ids=f['ids'];rgb=f['rgb']
    # Preserve original singleton numerical path for every selected camera frame.
    feats=[vision(im) for im in rgb];np.savez_compressed(out/'encoding.npz',ids=ids,**{k:np.stack([v[k] for v in feats]) for k in feats[0]})


def analyze(root,upstream):
    from scipy.stats import rankdata
    from itertools import combinations
    import sys
    sys.path.insert(0,str(upstream));from action_frame import camera,encode,load_source
    import torch
    torch.set_num_threads(2);study=root.parent/'dec28_straight';out=root/'geometry';idx=json.loads((out/'index.json').read_text());spec=json.loads((root/'protocol.json').read_text());case={r['key']:r for r in spec['cases']}
    rr=[v for v in json.loads((study/'counterfactual/protocol.json').read_text())['rows'] if v['split']=='train'];initial,future=load_source(study,rr)
    modes=('raw_euclidean','raw_metric','straight_euclidean','straight_metric');vectors={};basis={};scales={};var={}
    with np.load(out/'encoding.npz') as enc,np.load(root/'forward.npz') as f:
        hsh=enc['ids'].tolist()
        for rep,tag in [('raw','raw'),('straight','guarded_straight')]:
            net=camera(study,tag,11);x=encode(net,future)-encode(net,initial)[:,None,None];v=enc[rep]
            for mode in [i for i in modes if i.startswith(rep+'_')]:
                w=f[mode+'_w'];z=x.reshape(-1,544);z=z@w if w.size else z;live=v@w if w.size else v
                cov=np.cov(z.T);vals,axes=np.linalg.eigh(cov);axes=axes[:,-3:][:,::-1];var[mode]=(vals[-3:][::-1]/vals.sum()).tolist();basis[mode]=axes
                scales[mode]=float(np.sqrt(np.mean(np.square(z).sum(-1))));vectors[mode]=dict(zip(hsh,live))
    screen={};edges=[];nodes=[];draws={};dists={}
    for name,ix in idx.items():
        r=case[name];key=f'{r["suite"]}_{r["task"]}';screen[name]={}
        with np.load(root/'native'/(name+'.npz')) as f:
            q=f['q'];acts=f['actions'];goal=f['goal_q'][:,-1];q0=f['q0'];start=ix['rows'][0][0][0]
            for i,g in enumerate(FAMILIES):
                end=ix['goals'][i];qg=goal[i];branches={};scene={};targets={}
                for mode in modes:targets[mode]=(((vectors[mode][end]-vectors[mode][start])@basis[mode])/scales[mode]).round(5).tolist()
                for j,a in enumerate(ARMS):
                    qr=np.concatenate([q0[None],q[i,j,3::4]]);jaw=(np.abs(qr[:,6]-qr[:,7])-abs(qg[6]-qg[7]))
                    xyz=(qr[:,:3]-qg[:3]);physical=1000*np.sqrt((xyz*xyz).sum(1)+jaw*jaw);coords={};dst={};kimgs=ix['rows'][i][j]
                    for mode in modes:
                        z=np.stack([vectors[mode][kk] for kk in kimgs]);coords[mode]=((z-z[0])@basis[mode]/scales[mode]).round(5).tolist();dst[mode]=np.linalg.norm(z-vectors[mode][end],axis=1)/scales[mode]
                    scene[a]=dict(geometry=coords,physical_mm=physical.round(2).tolist(),goal_dist={m:v.round(4).tolist()for m,v in dst.items()})
                    for t in range(4):
                        head=tuple(acts[i,j,:t]);step=int(acts[i,j,t]);entry={'physical':float(physical[t]-physical[t+1]),**{m:float(v[t]-v[t+1]) for m,v in dst.items()}}
                        if (head,step) in branches:assert max(abs(branches[(head,step)][m]-entry[m]) for m in entry)<1e-5
                        else:branches[(head,step)]=entry
                tmp=defaultdict(list)
                for (h,a),e in branches.items():edges.append(dict(task=key,type=g,**e));tmp[h].append(e)
                for ps in tmp.values():
                    for a,b in combinations(ps,2):nodes.append(dict(task=key,**{m:a[m]-b[m] for m in a}))
                screen[name][g]=dict(target=targets,arms=scene)
    def aggregate(kind,values,cut):
        all_tasks=sorted({r['task']for r in values});group={};contrast={}
        for m in modes:
            gr={}
            for t in all_tasks:
                js=[r for r in values if r['task']==t];p=np.array([r['physical'] for r in js]);z=np.array([r[m] for r in js]);valid=abs(p)>cut
                if not valid.any():continue
                success=np.where(abs(z[valid])<=1.e-8,.5,(p[valid]*z[valid]>0).astype(float));rho=np.corrcoef(rankdata(p),rankdata(z))[0,1]
                gr[t]=dict(direction=float(success.mean()),rho=float(rho),n=int(valid.sum()))
            v=np.array(list(x['direction'] for x in gr.values()));bo=np.random.default_rng(7742).integers(0,len(v),(20000,len(v)))
            group[m]=dict(macro=float(v.mean()),direction95=np.quantile(v[bo].mean(1),[.025,.975]).tolist(),spearman=float(np.mean([a['rho']for a in gr.values()])),tasks=gr)
        for a,b in [('raw_metric','raw_euclidean'),('straight_metric','straight_euclidean')]:
            ts=sorted(group[a]['tasks']);v=np.array([group[a]['tasks'][g]['direction']-group[b]['tasks'][g]['direction'] for g in ts]);bo=np.random.default_rng(7742).integers(0,len(v),(20000,len(v)));contrast[a]=dict(delta=float(v.mean()),cluster95=np.quantile(v[bo].mean(1),[.025,.975]).tolist())
        return dict(raw_n=len(values),included=sum(abs(r['physical'])>cut for r in values),values=group,paired=contrast)
    audit=dict(source_basis_var=var,scales=scales,unique_camera_images=len(hsh),edges=aggregate('edge',edges,.25),matched_choices=aggregate('pair',nodes,.5),groups=len(idx));save(out/'scores.json',audit);save(out/'paths.json',screen)
    from geometry_viewer import render
    render(root,screen,audit)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['register','bundle','inference','analyze']);p.add_argument('root',type=Path);p.add_argument('--dino',type=Path);p.add_argument('--upstream',type=Path);a=p.parse_args()
    if a.mode=='register':register(a.root)
    elif a.mode=='bundle':bundle(a.root)
    elif a.mode=='inference':inference(a.root,a.dino)
    else:analyze(a.root,a.upstream)
