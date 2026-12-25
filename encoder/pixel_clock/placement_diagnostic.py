"""Post-fit timing/content diagnostic; keep the signed endpoints and all weights unchanged."""
import argparse
import json
from pathlib import Path
import numpy as np


def summary(d,task):
    by=np.array([d[task==t].mean() for t in np.unique(task)])
    boot=np.random.default_rng(251225).choice(by,(10000,len(by))).mean(1)
    return dict(mean=float(by.mean()),task_95=np.quantile(boot,[.025,.975]).tolist(),by_task=by.tolist())


def run(root):
    original=json.loads((root/'protocol.json').read_text());ordered=original['windows'];a=root/'results'
    with np.load(root/'costs.npz') as c:
        ci=[i for i,x in enumerate(ordered) if x['split']=='calibration'];source=c['cost'][ci];tr=source.mean(0)
    with np.load(a/'deployment_scores.npz') as raw:
        task=raw['task'];C=raw['cost'];index=np.arange(len(C));best=int(tr.argmin());const=C[:,best];out={}
        for level in (1,4,8):
            section={}
            for mode in ('geometry','direct','frozen_geometry','frozen_direct'):
                scores=raw[f'L{level}_{mode}_scores'].mean(0);choice=np.pad(scores>=0,((0,0),(0,1)),constant_values=True).argmax(1);actual=C[index,choice]
                marginal=np.zeros(len(C))
                for t in np.unique(task):
                    ids=task==t;freq=np.bincount(choice[ids],minlength=5)/ids.sum();marginal[ids]=C[ids]@freq
                section[mode]=dict(cost=float(actual.mean()),fraction_at_source_best_constant=float((choice==best).mean()),
                  actual_minus_source_best_constant=summary(actual-const,task),actual_minus_permuted_same_task=summary(actual-marginal,task),
                  average_permuted_cost=float(marginal.mean()),changed_from_fixed8=int(np.sum(choice!=2)),
                  improvements_over_fixed8=int(np.sum(actual<C[:,2]-1e-10)),worsened_vs_fixed8=int(np.sum(actual>C[:,2]+1e-10)))
            out[str(level)]=section
    (a/'placement_diagnostic.json').write_text(json.dumps(dict(scope='Post-fit explanatory comparison on the existing sealed models. None of these statistics selected or changed a policy.',
        expected_randomization='Randomly reassign the actual selected phase among the 20 windows of the same held-out instruction. Uses the exact expectation of that permutation, preserving each task’s complete observed duration histogram.',
        source_calibration_windows=len(ci),source_phase_means=tr.tolist(),source_best_constant_phase=6+best,target_source_constant_cost=float(const.mean()),
        target_phase_means=C.mean(0).tolist(),levels=out),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
