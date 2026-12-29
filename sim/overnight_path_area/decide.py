"""Source-only fit and label-free ensemble prediction for both physical cohorts."""
import sys
from pathlib import Path
import numpy as np
from geometry import NAMES,algebra,fit,predict,read,save,sha


def run(root,part):
    old=root.parent/'recovery_credit'
    labels=read(old/'calibration.json')
    ids=read(root/(part+'_emissions.json'))['ids'];out={};weights={}
    if part=='source':
        assert len(labels)==60 and set(ids[:60])==set(labels) and set(ids[60:]).isdisjoint(labels)
        y=np.array([labels[i]['decision']-labels[i]['carry'] for i in ids[:60]],dtype=float)
        save(root/'algebra.json',algebra())
    else:
        lock=read(root/'fit_lock.json');assert len(ids)==90 and len(set(ids))==90
    with np.load(root/(part+'_paths.npz')) as projections:
        for kind in ('frozen','adapted'):
            seeds={}
            for seed in (11,22,33):
                key=f'{kind}_{seed}';x=projections[key]
                weight=root/'models'/(key+'.npz')
                if part=='source':
                    model=fit(x[:60],y);np.savez_compressed(weight,**model)
                else:
                    assert sha(weight)==lock['weights'][key]
                    with np.load(weight) as saved:model={k:saved[k] for k in saved.files}
                weights[key]=sha(weight);seeds[str(seed)]={k:v.tolist() for k,v in predict(model,x).items()}
            for name in NAMES:
                key=kind+'_'+name;each=np.asarray([v[name] for v in seeds.values()])
                d=each.mean(0)
                cut=float(np.median(d[:60])) if part=='source' else lock['thresholds'][key]
                out[key]=dict(prediction=d.tolist(),positive=(d>0).tolist(),source_median=(d>cut).tolist(),threshold=cut,
                              seed_predictions=each.tolist(),seed_medians=(np.median(each[:,:60],axis=1).tolist() if part=='source' else lock['seed_thresholds'][key]))
    outfile=root/(part+'_decisions.json');save(outfile,dict(ids=ids,models=out))
    base=dict(protocol=sha(root/'protocol.json'),weights=weights,decisions=sha(outfile),
              emissions=sha(root/(part+'_emissions.json')),paths=sha(root/(part+'_paths.npz')),
              source_training_ids=list(labels),geometry=sha(Path(__file__).parent/'geometry.py'),
              emission_code=sha(Path(__file__).parent/'emit.py'),decision_code=sha(Path(__file__)))
    if part=='source':
        save(root/'fit_lock.json',dict(**base,algebra=sha(root/'algebra.json'),
             calibration=sha(old/'calibration.json'),thresholds={k:v['threshold'] for k,v in out.items()},
             seed_thresholds={k:v['seed_medians'] for k,v in out.items()}))
    else:save(root/'fresh_lock.json',dict(**base,fit_lock=sha(root/'fit_lock.json')))


if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
