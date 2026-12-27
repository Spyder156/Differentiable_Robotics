"""Report paired task uncertainty separately from variation across initialization seeds."""
import argparse,json
from pathlib import Path
import numpy as np


def display_groups(root):
    methods={'Raw DINO':('fixed_raw','raw'),'Causal EMA':('fixed_ema','ema'),'INERTIA v1c':('fixed_inertia','inertia')}
    for size in ['small','large']:
        for loss in ['prediction','straight']:
            for label,stem,probe in [('Guarded','guard','guard_models' if size=='small' else 'guard'),('Mild','mild','models' if size=='small' else 'mild')]:
                title=f'{label} {size} {loss}';methods[title]=(f'{stem}_{size}_{loss}',f'{probe}_{size}_{loss}')
    for title,stem in [('Spatial transport','transport'),('Same-site control','same_site')]:methods[title]=('transport_'+stem,'models_'+stem)
    for family in ['lastblock','frozen']:
        for loss in ['prediction','straight']:methods[f'Pixel {family} {loss}']=(f'pixel_{family}_{loss}','')
    tables={};units={}
    def taskmetric(label,name,records):
        means=np.array(records);unit=np.mean(means,axis=0);boot=np.random.default_rng(194311).integers(len(unit),size=(10000,len(unit)))
        tables[label][name]=dict(value=float(unit.mean()),interval=np.percentile(unit[boot].mean(1),[2.5,97.5]).tolist(),seed_means=means.mean(1).tolist(),tasks=len(unit))
        units[(label,name)]=unit
    for title,(stem,probe) in methods.items():
        files=[root/'assay'/f'{stem}_{s}.json' for s in [11,22,33]]
        if not all(f.exists() for f in files):continue
        assays=[json.loads(f.read_text()) for f in files];tables[title]={}
        for dest,j in [('physical_event_accuracy',3),('goal_planning_accuracy',4),('command_permutation_accuracy',5),('jaw_error_mm',6),('ee_error_mm',7)]:
            taskmetric(title,dest,[np.array(r['physical']['task_means'])[:,j] for r in assays])
        if all('mug' in r for r in assays):taskmetric(title,'delivered_mug_identity',[r['mug']['group_means'] for r in assays])
        wf=[root/'world_audit'/f'{stem}_{s}.json' for s in (11,22,33)]
        if all(p.exists() for p in wf):
            w=[json.loads(p.read_text())['results']['4'] for p in wf]
            for key,j in [('forecast_over_persistence_12ticks',13),('conditional_command_rank',7),('command_rank_one',8)]:
                taskmetric(title,key,[np.array(r['task_means'])[:,j] for r in w])
        if stem.startswith('pixel_'):
            arm=stem[len('pixel_'):]
            pf=[root/'pixel/holdout'/f'{arm}_{s}.json' for s in (11,22,33)]
            if all(p.is_file() for p in pf):
                pr=[json.loads(p.read_text()) for p in pf]
                for key,j in [('expert_command_mae',4),('signed_turn_loss',5),('scene_rank',6),('forecast_over_persistence_12ticks',8)]:
                    taskmetric(title,key,[np.array(r['task_means'])[:,j] for r in pr])
        if probe:
            pf=[root/'probes'/f'{probe}.json'] if probe in ('raw','ema','inertia') else [root/'probes'/f'{probe}_{s}.json' for s in (11,22,33)]
            if all(p.exists() for p in pf):
                pr=[json.loads(p.read_text()) for p in pf]
                for key,j in [('expert_command_mae',4),('signed_turn_loss',5),('regional_signed_turn_loss',6),('scene_rank',7),('scene_PC3_energy',8),('step_rms',9)]:
                    taskmetric(title,key,[np.array(r['task_means'])[:,j] for r in pr])
    contrasts={}
    pairs=[('Guarded small straight','Guarded small prediction'),('Mild small straight','Mild small prediction'),('Guarded large straight','Guarded large prediction'),('Mild large straight','Mild large prediction'),('Guarded small straight','Raw DINO'),('Spatial transport','Same-site control'),('INERTIA v1c','Raw DINO'),('Pixel lastblock straight','Pixel lastblock prediction'),('Pixel lastblock straight','Pixel frozen straight')]
    for a,b in pairs:
        if a not in tables or b not in tables:continue
        key=a+' minus '+b;contrasts[key]={}
        for name in tables[a].keys()&tables[b].keys():
            diff=units[(a,name)]-units[(b,name)];rng=np.random.default_rng(88651)
            boot=rng.choice(diff,(10000,len(diff))).mean(1)
            contrasts[key][name]=dict(delta=float(diff.mean()),ci=np.percentile(boot,[2.5,97.5]).tolist(),unit_count=len(diff))
    cf=root/'counterfactual/novel.json';summary=dict(methods=tables,contrasts=contrasts)
    if cf.exists():
        rows=json.loads(cf.read_text())['results'];allv={}
        for arm in ['demo_only','factual','unpaired','paired']:
            v=np.stack([rows[f'{arm}_{s}']['summary']['task_means'] for s in (11,22,33)]);allv[arm]=v.mean(0)
        entry={}
        for arm in allv:
            for ref in [None,'demo_only','unpaired']:
                if arm==ref:continue
                x=allv[arm] if ref is None else allv[arm]-allv[ref]
                rng=np.random.default_rng(66311);boot=x[rng.integers(len(x),size=(10000,len(x)))].mean(1)
                entry[arm if ref is None else arm+' minus '+ref]=dict(macro=x.mean(0).tolist(),interval=np.percentile(boot,[2.5,97.5],axis=0).tolist())
        summary['counterfactual']=entry
    (root/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    return summary
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();display_groups(a.root)

