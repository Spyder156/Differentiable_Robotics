"""Task-cluster paired estimates for exploratory credit and sensor timing interventions."""
import argparse
import json
from pathlib import Path
import numpy as np
from credit_evaluate import summarize


def main(root):
    folder=root/'ablations/results';allarms={};bytask={}
    for family in ('models','inertia_models'):
        modes=('trained','initial','detached') if family=='inertia_models' else ('trained','fixed','initial','detached')
        for mode in modes:
            seeds=[json.loads((folder/f'{family}_{mode}_s{s}.json').read_text()) for s in (11,22,33)]
            for arm in seeds[0]:
                key=f'{family}_{mode}_{arm}';population=[r for seed in seeds for r in seed[arm]['episodes']];pooled=summarize(population);pooled['events_per_seed']=pooled['events']//3;allarms[key]=pooled
                task_ids=sorted({r['task'] for r in population});bytask[key]={}
                for task in task_ids:bytask[key][task]=summarize([r for r in population if r['task']==task])
    delta={};rng=np.random.default_rng(917)
    for family in ('models','inertia_models'):
        ref=family+'_trained_normal';other=[family+'_'+x for x in ('initial_normal','detached_normal','trained_gripper_clock','trained_lag3_command','trained_lag3_fingers','trained_lag3_both_gripper','trained_lag3_vision')]
        for o in other:
            entry={}
            for measure in ('action_mae','near','pre','after','span'):
                d=np.array([bytask[ref][k][measure]-bytask[o][k][measure] for k in bytask[ref]]);boot=d[rng.integers(len(d),size=(10000,len(d)))].mean(1);entry[measure]=dict(task_macro_difference=float(d.mean()),task_cluster95=np.percentile(boot,[2.5,97.5]).tolist())
            delta[ref+'_minus_'+o]=entry
    (root/'ablations/summary.json').write_text(json.dumps(dict(definition='All controls exploratory. Complete 40-tick blocks get exactly four launches. Prefix held-out data are expert observations. Three-tick latencies affect only the gate, while the destination residual and feedback decoder retain current observed inputs.',pooled=allarms,paired_task=delta),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('base',type=Path);main(p.parse_args().base)
