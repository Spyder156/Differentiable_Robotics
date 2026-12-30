"""Count distinct physical terminal-reward evidence and repeat exposures in the actual optimizer stream."""
import hashlib
import json

import numpy as np

from protocol import ROOT,digest,record


def load(release):
    sensor=release/'sensor.npz'
    with np.load(sensor) as s:
        selected=np.flatnonzero(s['split']=='fit')
        ids=s['id']
        donors=s['donor'] if 'donor' in s else np.full(len(ids),'fixed')
    with np.load(release/'rewards.npz') as r:
        assert np.array_equal(ids,r['ids'])
        delta=r['reward'][:,0]-r['reward'][:,1]
    return selected,ids,donors,delta


def scenarios(root):
    if not (root/'models/weights_lock.json').is_file():
        return
    base,ids,_,y=load(root/'source/release')
    yield 'middle_single_fork',[base],y,ids,root/'models','joint_binary','stream'
    if not (root/'onpolicy/models/weights_lock.json').is_file():
        return
    extra,added,_,labels=load(root/'onpolicy/release')
    # Previous and new observed examples use different collector IDs, including the donor identity.
    together=np.concatenate([np.char.add('initial/',ids),np.char.add('revisited/',added)])
    yield 'middle_own_visits',[base,extra+len(ids)],np.r_[y,labels],together,root/'onpolicy/models','new_return','stream'
    folder=root/'mature'
    if (folder/'fits/weights_lock.json').is_file():
        fit,ids,donors,y=load(folder/'source/release')
        yield 'mature_own_visits',[fit[donors[fit]==d] for d in ('direct','turn')],y,ids,folder/'fits','true','source_order'


def summarize(draws,adv,ids):
    values=adv[draws];sampled=draws[values!=0]
    return dict(updates=len(draws),sample_draws=int(draws.size),positive_draws=int((values>0).sum()),
                negative_draws=int((values<0).sum()),equal_return_draws=int((values==0).sum()),
                batches_with_any_goal_difference=int((values!=0).any(axis=1).sum()),
                batches_with_no_goal_difference=int((values==0).all(axis=1).sum()),
                unique_informative_examples=len(np.unique(sampled)),
                repetitions_by_example={str(ids[i]):int(n) for i,n in zip(*np.unique(sampled,return_counts=True))})


def run(root=ROOT):
    out={}
    for stage,groups,y,ids,folder,name,key in scenarios(root):
        source=np.concatenate(groups);stage_results={}
        for seed in (11,22,33):
            rng=np.random.default_rng(seed);batch_size=24//len(groups)
            samples=np.stack([np.concatenate([rng.choice(g,batch_size,replace=True) for g in groups]) for _ in range(240)])
            h=hashlib.sha256(samples.astype('<i8').tobytes()).hexdigest()
            files={mode:folder/f'{name}_{mode}_{seed}.json' for mode in ('direct','turn')}
            receipts={m:json.loads(p.read_text()) for m,p in files.items()}
            assert all(h==r[key] for r in receipts.values())
            assert len(np.unique(ids))==len(ids)
            stage_results[seed]=dict(stream=h,receipts={m:digest(p)for m,p in files.items()},
                    prefixes={str(n):summarize(samples[:n],y,ids)for n in (10,30,60,120,240)})
        informative=[str(ids[i]).split('/')[-1].rsplit('_',1)[0] for i in source[y[source]!=0]]
        out[stage]=dict(informative_starting_scenes=len(set(informative)),
                         informative_instructions=len({v.split('_i')[0] for v in informative}),
                         fitting_examples=len(source),informative_available=int((y[source]!=0).sum()),
                         earlier_only=int((y[source]>0).sum()),defer_only=int((y[source]<0).sum()),fits=stage_results)
    record(root/'training_exposure.json',dict(stages=out,
           meaning='Draws from samples with opposite whole-task goals can supply a terminal-reward derivative. Counts reconstruct the actual ordered optimizer stream and verify its full SHA against both fitted heads. Repeated draws of one physical fork remain one distinct intervention. Several interventions may share an instruction or starting scene. KL regularization and optimizer momentum can still change weights on a batch with equal terminal goals. Counts are before any label masking.'))


if __name__=='__main__':
    run()
