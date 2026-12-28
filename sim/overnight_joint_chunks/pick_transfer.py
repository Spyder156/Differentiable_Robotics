"""Evaluate frozen action-trained turns on independent same-command physical acquisition pairs."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
from protocol import sha
from transfer_turns import MODES,norm

def register(root):
    p=root/'pick_transfer';p.mkdir(exist_ok=True)
    d=dict(question='Does the signed change in a frozen action-trained mixer distinguish a held object from an empty lift on independent, physically intervened trajectories with identical motor commands?',
        status='Registered after the fixed-actor trajectory exploration. No acquisition example fits a camera, mixer, cutter or motor parameter. Physical labels enter only the external retrieval gallery and evaluation. Whole-task results are scored elsewhere.',
        queries='One original full-rate eight-observation history per acquisition case ending at the acquisition study decision. Preserve absolute tick, seven previous commands at all eight observations, exterior RGB, instruction, measured arm and both fingers. Treat terminally missing decisions as missing. Keep all valid cases.',
        gallery='Use only the acquisition training split with different instruction text from each query. Only instructions with both outcomes contribute to prototypes. For each label normalize the within-instruction mean feature and then measure the difference to the equally weighted normalized gallery means for the two labels. Numeric turn magnitude uses distances to the two gallery mean magnitudes. No cross-episode training of representations.',
        score='Within the newtask and newlayout splits, compare each nominal episode to its intervention only when the measured held outcome differs. Tie gives half credit. Report prior-only baseline, reversals where the intervention helped, task-level intervals and actual numerator. Also rank within fixed source tape, target and manipulation type across new physical initial states.',
        controls='Compare fixed, direct, detached-turn, full-turn and physical-turn frozen action policies across three seeds, original and standardized camera, measured state and commands alone. Use the same frozen external scoring extraction. Compare signed turn, outgoing tangent, last state and scalar bend. Secondary test replaces measured robot and applied history with that of the nominal counterfactual; another replaces only the camera history. These transplants expose source of information and are separate from the natural inputs.',
        seeds=[11,22,33],modes=MODES,primary='Frozen geometric action mixer vs frozen direct action mixer, signed turn, ensemble margin on acquisition newtask. These are observer rankings at a fixed source decision, not replan success.')
    f=p/'protocol.json'
    if f.exists():assert json.loads(f.read_text())==json.loads(json.dumps(d))
    else:f.write_text(json.dumps(d,indent=2))
    return p

def descriptors(x):
    x=np.asarray(x,dtype='f');v=norm(np.diff(x[:,-3:],axis=1));d=v[:,-1]-v[:,-2]
    return {'signed_turn':norm(d),'direction':v[:,-1],'state':norm(x[:,-1]),'magnitude':np.linalg.norm(d,axis=1)}

def gallery(design,query,rows,exclude_family=False):
    task=np.array([r['instruction'] for r in rows]);train=np.array([r['split']=='train' for r in rows]);held=np.array([r['held'] for r in rows],bool)
    family=np.array([r['family'] for r in rows]);identities=list(dict.fromkeys((t,f if exclude_family else '') for t,f in zip(task[~train],family[~train])))
    results={}
    for key,x in design.items():
        y=query[key];pred=np.zeros(len(rows),'f')
        for name,fam in identities:
            mask=train&(task!=name);sel=(~train)&(task==name)
            if exclude_family:mask&=(family!=fam);sel&=(family==fam)
            valid=[u for u in np.unique(task[mask]) if np.any(mask&(task==u)&held) and np.any(mask&(task==u)&(~held))]
            def prototype(label):
                values=[x[mask&(task==u)&(held==label)].mean(0) for u in valid]
                if not values:raise ValueError((name,label))
                if x.ndim==1:return np.mean(values)
                return norm(norm(np.stack(values)).mean(0))
            a,b=prototype(True),prototype(False)
            if x.ndim==1:pred[sel]=np.abs(y[sel]-b)-np.abs(y[sel]-a)
            else:pred[sel]=y[sel]@(a-b)
        results[key]=pred
    return results

def analyze(pred,rows):
    from collections import defaultdict
    from scipy.stats import rankdata
    groups=defaultdict(list)
    for i,row in enumerate(rows):groups[(row['split'],row['group'])].append(i)
    results={}
    for split in ('newlayout','newtask'):
        hits=defaultdict(list);odds=[];natural=[];rev=[];within=defaultdict(list)
        for (s,g),ii in groups.items():
            if s!=split:continue
            nominal=[i for i in ii if rows[i]['mode']=='nominal']
            for j in ii:
                r=rows[j];within[(r['source'],r['mode'])].append(j)
            if not nominal:continue
            assert len(nominal)==1;i=nominal[0]
            for j in ii:
                r=rows[j]
                if r['held']==rows[i]['held']:continue
                delta=float(pred[j]-pred[i])*(1 if r['held'] else -1)
                ok=float(delta>0)+.5*float(delta==0);hits[r['instruction']].append(ok);odds.append(ok)
                (rev if r['held'] else natural).append(ok)
        macro=np.array([np.mean(v) for v in hits.values()])
        ci=np.quantile(np.random.default_rng(29).choice(macro,(3000,len(macro))).mean(1),[.025,.975]) if len(macro) else []
        strata=[]
        for k,ix in within.items():
            y=np.array([rows[i]['held'] for i in ix],bool);p=int(y.sum());n=len(y)-p
            if p and n:strata.append(float((rankdata(pred[ix])[y].sum()-p*(p+1)/2)/(p*n)))
        results[split]=dict(pairs=len(odds),points=float(sum(odds)),ranking=float(np.mean(odds)) if odds else None,
            query_tasks=len(macro),task_mean=float(macro.mean()) if len(macro) else None,task_ci=list(ci),
            per_task={k:float(np.mean(v)) for k,v in hits.items()},reversal_points=float(sum(rev)),reversals=len(rev),within_strata=len(strata),within_auc=float(np.mean(strata)) if strata else None)
    return results

def index(rows):
    lookup={r['group']:i for i,r in enumerate(rows) if r['mode']=='nominal'}
    return np.array([lookup.get(r['group'],i) for i,r in enumerate(rows)]),np.array([r['group'] in lookup for r in rows])

def prepare(root,src):
    from native import Camera
    import os,re
    info=json.loads((src/'complete.json').read_text());camera=Camera(root/'inputs',Path(os.environ['INERTIA_V1C']))
    blocks=[];robot=[];commands=[];ticks=[];languages=[];rows=[]
    for f,ref in sorted(info['files'].items()):
        if f.startswith('validation_'):continue
        path=src/f;assert sha(path)==ref['sha256']
        with np.load(path) as d:
            frames=d['rgb'];seen={};unique=[];positions=[]
            for i,clip in enumerate(frames):
                mapping=[]
                for img in clip:
                    key=hashlib.sha256(img.tobytes()).digest()
                    if key not in seen:seen[key]=len(unique);unique.append(img)
                    mapping.append(seen[key])
                positions.append(mapping)
            encoded=np.concatenate([camera.encode(unique[i:i+8]) for i in range(0,len(unique),8)])
            blocks.append(encoded[np.array(positions)]);robot.append(d['q']);commands.append(d['prev']);ticks.append(d['ticks'])
            langs=[]
            for i,uid in enumerate(d['id']):
                name=str(d['instruction'][i]);langs.append(camera.ids[camera.clean(name)])
                target=str(d['target_object'][i]);fam=re.sub(r'_[0-9]+$','',target)
                rows.append(dict(id=str(uid),instruction=name,source=str(d['source_tape'][i])+'/'+str(d['target_index'][i]),mode=str(d['condition'][i]),group=str(d['group'][i]),split=str(d['split'][i]),family=fam,held=bool(d['held_by_decision'][i])))
            languages.append(langs)
    lang=camera.language[torch.as_tensor(np.concatenate(languages),device='cuda')];del camera;torch.cuda.empty_cache()
    return rows,[np.concatenate(v) for v in (blocks,robot,commands,ticks)],lang

def run(root):
    from joint import JointActor
    out=register(root);src=root/'data/acquisition_transfer';torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.18)
    rows,arrays,lang=prepare(root,src)
    nominal,ok=index(rows);check=np.array([r['split']!='train' for r in rows])&ok
    for i in np.flatnonzero(check):
        assert np.array_equal(arrays[2][i],arrays[2][nominal[i]]) and np.array_equal(arrays[3][i],arrays[3][nominal[i]])
    z,q,u,t=[torch.as_tensor(v,device='cuda') for v in arrays]
    ensembles={};scores={};outrows={};weight_sha={}
    def record(name,view,margins):
        k=name+'/'+view
        scores[k]={axis:analyze(v,rows) for axis,v in margins.items()}
        outrows[k]={axis:v.astype('f') for axis,v in margins.items()}
    def baseline(name,x):
        d=descriptors(x);record(name,'natural',gallery(d,d,rows))
    baseline('camera_original',arrays[0]);baseline('measured_state',arrays[1]);baseline('applied_commands',arrays[2])
    base_rate={}
    for m in {r['mode'] for r in rows}:
        ys=[r['held'] for r in rows if r['mode']==m and r['split']=='train'];base_rate[m]=float(np.mean(ys))
    record('source_condition_prior','natural',dict(state=np.array([base_rate[r['mode']] for r in rows])))
    for m in MODES:
        for seed in (11,22,33):
            name=f'{m}_{seed}';w=root/'models'/(name+'.pt')
            weight_sha[name]=sha(w);assert weight_sha[name]==json.loads((root/'locks'/(name+'.json')).read_text())['weight']
            model=JointActor(m).cuda().eval();model.load_state_dict(torch.load(w,map_location='cpu',weights_only=True)['state'])
            if m==MODES[0] and seed==11:baseline('camera_standardized',((z.float()-model.vm)/model.vs).cpu().numpy())
            ref=None
            for view in ('natural','nominal_robot','nominal_camera'):
                chunks=[]
                for off in range(0,len(rows),24):
                    i=np.arange(off,min(off+24,len(rows)));j=np.where(check[i],nominal[i],i)
                    vi=j if view=='nominal_camera' else i;qi=j if view=='nominal_robot' else i
                    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                        path=model.observe(z[vi].float(),q[qi],u[qi],t[i],lang[i])[1]
                    chunks.append(path[:,-3:].float().cpu().numpy())
                d=descriptors(np.concatenate(chunks))
                if view=='natural':ref=d
                margins=gallery(ref,d,rows);record(name,view,margins)
                ensembles.setdefault((m,view),[]).append(margins)
                if view=='natural':
                    strict=gallery(ref,d,rows,exclude_family=True);record(name,'other_target_family',strict)
                    ensembles.setdefault((m,'other_target_family'),[]).append(strict)
            del model;torch.cuda.empty_cache();print('Scored',name,flush=True)
    for (name,view),values in ensembles.items():
        record(name+'_ensemble',view,{k:np.mean([v[k] for v in values],axis=0) for k in values[0]})
    with (out/'margins.npz').open('wb') as f:np.savez_compressed(f,**{m+'/'+k:v for m,q0 in outrows.items() for k,v in q0.items()})
    (out/'rows.json').write_text(json.dumps(rows,indent=2))
    (out/'scores.json').write_text(json.dumps(dict(results=scores,weights=weight_sha,input_sha256=sha(src/'complete.json'),
        excluded=json.loads((src/'complete.json').read_text())['excluded'],available=len(rows),matched_eval_feedback=int(check.sum())),indent=2,allow_nan=False))
    (out/'complete').write_text('Frozen observer transfer complete.\n')
if __name__=='__main__':
    (register if sys.argv[1]=='register' else run)(Path(sys.argv[2]))
