"""Audit quotas, start hashes and actual motor commands, then report paired native differences."""
import base64
import io
import json
from pathlib import Path
from collections import defaultdict
from itertools import product
import sys
import numpy as np
from PIL import Image

MODES=('act_fixed10','act_ensemble','destination_fixed10','hybrid_fixed10','hybrid_ensemble','hybrid_zero','hybrid_h5','hybrid_h15')
EXTRA=('act_first1','destination_zero','hybrid_first1','hybrid_refresh5','hybrid_refresh15')
SEEDS=(11,22)
STARTS=[(su,t,i) for i in (23,44) for su in ('spatial','object') for t in (0,4)]
PAIRS=[('act_ensemble','act_fixed10'),('destination_fixed10','act_fixed10'),('hybrid_fixed10','act_fixed10'),('hybrid_ensemble','act_ensemble'),('hybrid_fixed10','hybrid_zero'),('hybrid_fixed10','hybrid_h5'),('hybrid_fixed10','hybrid_h15')]


def build(root):
    bank=defaultdict(dict);starts={};gallery={};fields={}
    for f in sorted((root/'rows').glob('*.npz')):
        with np.load(f) as a:
            seed=int(a['seed']);mode=str(a['mode']);case=(str(a['suite']),int(a['task']),int(a['init']))
            if seed not in SEEDS or case not in STARTS or mode not in (*MODES,*EXTRA):raise ValueError(f)
            digest=(str(a['start_digest']),str(a['camera_digest']))
            if starts.setdefault(case,digest)!=digest:raise ValueError('Mismatched cameras or simulator starts')
            n=int(a['steps']);success=bool(a['success']);cadence=1 if mode.endswith(('ensemble','first1')) else 5 if mode.endswith('refresh5') else 15 if mode.endswith('refresh15') else 10
            if not np.array_equal(a['calls'],np.arange(0,n,cadence)) or a['actions'].shape!=(n,7) or not np.isfinite(a['actions']).all():raise ValueError('Invalid action trace')
            if a['times'][0]!=0 or a['times'][-1]!=n or len(a['times'])!=len(a['rgb']):raise ValueError('Missing real frames')
            receipt=json.loads((root/'models'/f"{mode.split('_')[0]}_{seed}.json").read_text())
            if receipt['model']!=str(a['model_sha256']):raise ValueError('Weight drift')
            bank[mode][(seed,*case)]=(int(success),int(len(a['calls'])),n)
            if seed==11:
                frames=a['rgb'][np.linspace(0,len(a['rgb'])-1,5).astype(int)]
                im=Image.fromarray(np.concatenate(frames,axis=1));s=io.BytesIO();im.save(s,format='WEBP',quality=75)
                gallery[(mode,case)]=base64.b64encode(s.getvalue()).decode()
    counts={k:len(bank[k]) for k in MODES}
    if not all(n==16 for n in counts.values()):print(counts);return False
    full=all(len(bank[m])==16 for m in EXTRA)
    methods=(*MODES,*EXTRA) if full else MODES
    summary={}
    for mode in methods:
        a=np.array(list(bank[mode].values()));summary[mode]=dict(success=int(a[:,0].sum()),trials=len(a),calls=int(a[:,1].sum()),steps=int(a[:,2].sum()),calls_per_100_actions=float(100*a[:,1].sum()/a[:,2].sum()),by_seed={str(s):sum(v[0] for k,v in bank[mode].items() if k[0]==s) for s in SEEDS})
    comparisons={}
    for l,r in PAIRS+([('destination_fixed10','destination_zero'),('act_ensemble','act_first1'),('hybrid_ensemble','hybrid_first1'),('hybrid_refresh5','hybrid_fixed10'),('hybrid_refresh15','hybrid_fixed10')] if full else []):
        delta=np.array([bank[l][(s,*k)][0]-bank[r][(s,*k)][0] for s in SEEDS for k in STARTS]).reshape(2,2,4)
        rg=np.random.default_rng(1227);b=[]
        for _ in range(4000):
            st=rg.integers(2,size=(2,4));tasks=np.r_[rg.integers(2,size=2),2+rg.integers(2,size=2)]
            b.append(delta[rg.integers(2,size=(2,1,1)),st[None],tasks[None,None]].mean())
        w=int((delta>0).sum());v=int((delta<0).sum())
        by_task=delta.sum(axis=(0,1))
        perm=[abs(np.dot(sign,by_task)) for sign in product((-1,1),repeat=4)]
        comparisons[l+' vs '+r]=dict(delta=float(delta.mean()),wins=w,losses=v,ties=16-w-v,bootstrap_seed_task_start95=np.quantile(b,[.025,.975]).tolist(),
                                      task_sign_flip_exact_p=float(np.mean(np.array(perm)>=abs(by_task.sum()))))
    spec=dict(arms=summary,paired=comparisons,unique_native_starts=8,training_seeds=SEEDS)
    (root/'results.json').write_text(json.dumps(spec,indent=2))
    rows=''.join(f'<tr><td>{m}</td><td>{v["success"]}/16</td><td>{v["by_seed"]["11"]}, {v["by_seed"]["22"]}</td><td>{v["calls_per_100_actions"]:.1f}</td></tr>' for m,v in summary.items())
    films=''
    for case in STARTS:
        films+='<details><summary>'+str(case)+'</summary>'
        for m in methods:
            ok=bank[m][(11,*case)][0]
            films+=f'<p>{m} · seed 11 · {"success" if ok else "failure"}</p><img src="data:image/webp;base64,{gallery[(m,case)]}">'
        films+='</details>'
    contrasts=''.join(f'<tr><td>{k}</td><td>{v["wins"]} / {v["losses"]}</td><td>{100*v["delta"]:+.1f}</td><td>{v["task_sign_flip_exact_p"]:.3g}</td></tr>' for k,v in comparisons.items())
    explanation=('<h2>What changed between the motors?</h2><ul><li><b>ACT</b> predicts a sequence of 16 arm/gripper commands from a six-frame causal history. A Transformer learns that sequence with a training-only conditional variational posterior. At deployment the latent is set to zero.</li>'
       '<li><b>Destination</b> predicts a displacement in the task-conditioned visual embedding. A feedback decoder reads that token, the live state and the previous applied command on each step.</li>'
       '<li><b>Hybrid</b> conditions a Transformer action sequence on its predicted destination. Zeroing this vector at deployment tests whether the trained sequence actually uses it.</li></ul>'
       '<p>Fixed-ten executes a sequence for ten control ticks. Temporal ensembling asks for a new sequence every tick and combines overlapping predictions. First-command modes replan just as frequently and execute only the newest command. Every policy encodes each camera observation. Requested horizon changes what future state is predicted; refresh interval changes how long the robot executes a plan.</p>')
    paired_table='<h2>Paired task outcomes</h2><table><tr><th>First versus second</th><th>Wins / losses</th><th>Difference, pp</th><th>Four-task exact sign-flip p</th></tr>'+contrasts+'</table><p>The same eight physical starts appear under both training seeds. The test flips the sign of each whole task contrast. Four task names and few discordant outcomes give limited resolution.</p>'
    (root/'index.html').write_text('<!doctype html><meta charset=utf-8><title>ACT and learned destinations</title><style>body{max-width:900px;margin:40px auto;padding:0 20px;font:16px/1.5 system-ui}td,th{padding:5px 10px;text-align:left}img{width:100%}summary{cursor:pointer;padding:10px}</style><h1>ACT and learned destination tokens</h1><p>Four familiar LIBERO task names, two held-out simulator starts, two independently trained policies per architecture. Every controller uses the same camera, instruction-conditioned features, measured gripper and previous commands.</p>'+explanation+'<table><tr><th>Policy</th><th>Goals met</th><th>Successes by seed (8 each)</th><th>Planner calls / 100 controls</th></tr>'+rows+'</table>'+paired_table+'<h2>Matched native camera footage</h2><p>Each filmstrip samples five times, including the starting and terminal image. Expand a shared task and start to compare the same seed.</p>'+films)
    if full:(root/'extra-complete.json').write_text(json.dumps(spec,indent=2))
    print(json.dumps(spec),flush=True);return full


if __name__=='__main__':build(Path(sys.argv[1]))
