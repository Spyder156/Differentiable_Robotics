"""Task-clustered action-error comparisons from frozen full demonstration replays."""
import argparse
import json
from pathlib import Path
import numpy as np


def model_summary(seeds,arm):
    sample=seeds[0];nframes=sum(e['frames'] for e in sample)
    per_episode=np.array([[e['arms'][arm]['mae'] for e in seed] for seed in seeds]).mean(0)
    frames=np.array([e['frames'] for e in sample]);task=np.array([e['task'] for e in sample]);task_ids=np.unique(task)
    calls=[sum(e['arms'][arm]['calls'] for e in seed) for seed in seeds]
    durations=np.concatenate([e['arms'][arm]['durations'][:-1] for seed in seeds for e in seed]);macro=[np.average(per_episode[task==t],weights=frames[task==t]) for t in task_ids]
    return dict(episodes=len(sample),tasks=task_ids.tolist(),frames=nframes,action_mae=float(np.average(per_episode,weights=frames)),task_macro_mae=float(np.mean(macro)),
                task_mae=macro,mean_calls_per100=float(np.mean(calls)*100/nframes),duration_p10_p50_p90=np.quantile(durations,[.1,.5,.9]).tolist())


def difference(a,b):
    if a['tasks']!=b['tasks']:raise ValueError('Unpaired task sets')
    delta=np.array(a['task_mae'])-b['task_mae'];rng=np.random.default_rng(17319)
    draw=delta[rng.integers(len(delta),size=(10000,len(delta)))].mean(1)
    return dict(task_macro_delta=float(delta.mean()),task_cluster_bootstrap95=np.percentile(draw,[2.5,97.5]).tolist(),tasks=len(delta))


def main(root):
    all_results={}
    for split in ('validation','unseen'):
        metrics={};inertia_diagnostics={}
        for folder,arms in [('models',['anchor','fixed','geometry','free']),('inertia_models',['geometry','free'])]:
            fusion=folder=='inertia_models';files=root/'offline'/folder
            for mode in arms:
                name=('fusion_' if fusion else '')+mode
                sources=[files/'anchor.json'] if mode=='anchor' else [files/f'{mode}_s{seed}.json' for seed in (11,22,33)]
                seeds=[json.loads(p.read_text())[split] for p in sources]
                ids=[e['episode'] for e in seeds[0]]
                if any([e['episode'] for e in rows]!=ids for rows in seeds):raise ValueError('Unpaired episode sets across seeds')
                for arm in seeds[0][0]['arms']:metrics[name+'_'+arm]=model_summary(seeds,arm)
                if fusion:
                    allrows=[e for seed in seeds for e in seed];frames=sum(e['frames'] for e in allrows)
                    inertia_diagnostics[name]=dict(masked_mean_absolute_score_change=float(sum(e['mean_score_mask_difference']*e['frames'] for e in allrows)/frames),
                        masked_quota_boundary_disagreements_per100=float(sum(e['arms']['masked_quota40']['boundary_disagreements'] for e in allrows)*100/frames))
        pairs=[('fixed_native','anchor_native'),('geometry_native','fixed_native'),('geometry_native','free_native'),('geometry_native','geometry_fixed10'),('geometry_quota40','free_quota40'),('geometry_quota40','geometry_fixed10'),('fusion_geometry_quota40','fusion_free_quota40'),('fusion_geometry_quota40','geometry_quota40'),('fusion_geometry_quota40','fusion_geometry_masked_quota40'),('fusion_geometry_quota40','fusion_geometry_masked_yoked_quota40')]
        all_results[split]=dict(metrics=metrics,paired_deltas={a+'_minus_'+b:difference(metrics[a],metrics[b]) for a,b in pairs},inertia_diagnostics=inertia_diagnostics)
    (root/'offline/summary.json').write_text(json.dumps(all_results,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);main(p.parse_args().root)
