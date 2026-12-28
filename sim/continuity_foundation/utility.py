"""A separate source-only timing experiment using the duration of paired native branches."""
import json
from pathlib import Path

import numpy as np

def register(h):
    root=h/'continuity_foundation';spec=json.loads((root/'live_protocol.json').read_text())
    with np.load(root/'inputs.npz') as samples:
        target=[];stats={}
        for key,split,expected in zip(samples['key'],samples['split'],samples['success']):
            paths=[h/'dec28_clock'/('branches_'+split),h/'dec29_path_clock/branches_train']
            y=[];steps=[];starts=[]
            for label in ['late','early']:
                hits=[p/(key+'_'+label+'.npz') for p in paths if (p/(key+'_'+label+'.npz')).is_file()]
                assert len(hits)==1
                with np.load(hits[0]) as z:
                    horizon={'spatial':220,'object':280}[str(z['suite'])]
                    placed=int(z['success']);n=int(z['n']);starts.append(str(z['post']))
                    y.append(placed-.25*n/horizon);steps.append(n)
            assert starts[0]==starts[1] and np.array_equal(np.ceil(y).astype(int),expected)
            target.append(y)
            st=stats.setdefault(str(split),dict(pairs=0,success_changes=0,different_durations_tied_success=0))
            st['pairs']+=1;st['success_changes']+=int(expected[0]!=expected[1]);st['different_durations_tied_success']+=int(expected[0]==expected[1] and steps[0]!=steps[1])
    np.save(root/'utility_labels.npy',np.asarray(target,dtype='float32'))
    supplement=dict(roster=spec['roster'],source=stats,models=['utility_geometry','utility_direct'],cost=.25,
        preregistration='Separate secondary comparison triggered only by source counts. Same raw motor, action budget, adaptive path, training samples, optimizer, three seeds and causal observations. Native utility per branch: terminal success minus .25 times consumed fraction of task horizon. A success always has higher utility than a failure. Genuine time information exists for equally successful branches, with no new training events fabricated. Validation requires 25 or more updates for both arms.',
        evaluation='Report binary task success first, then control count on mutually solved starts. Arms frozen before first prospective simulator score is opened. No tuning on results. Camera readout sees neither duration nor native hidden state.')
    (root/'utility_protocol.json').write_text(json.dumps(supplement,indent=2))


def train(root):
    import torch
    from functools import partial
    from reader import VisualClock
    from path_model import sha,fit,load_data,SEEDS
    torch.set_num_threads(3)
    data=load_data(root/'inputs.npz');assert set(data['split'])=={'train','val'}
    data['success']=np.load(root/'utility_labels.npy')
    lock=dict(utility_protocol=sha(root/'utility_protocol.json'),source_labels=sha(root/'utility_labels.npy'),models={},threshold={})
    for kind in ['geometry','direct']:
        name='utility_'+kind;directory=root/'models'/name;directory.mkdir(exist_ok=True,parents=True);scores=[];digests=[]
        for seed in SEEDS:
            base=f'full_{kind}_{seed}_ordered1'
            fit(data,directory,'full',kind,seed,True,factory=partial(VisualClock,style='adaptive'),minimum_step=25)
            a=load_data(directory/(base+'.npz'));scores.append(a['score'][a['src']])
            digests.append(sha(directory/(base+'.pt')))
        lock['models'][name]=digests;lock['threshold'][name]=float(np.median(np.mean(scores,axis=0)))
    (root/'utility_fit.json').write_text(json.dumps(lock,indent=2))


if __name__=='__main__':
    import sys
    {'register':register,'train':train}[sys.argv[1]](Path(sys.argv[2]))
