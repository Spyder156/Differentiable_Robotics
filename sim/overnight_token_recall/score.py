"""Verify interventions, common-input decoder reads and native task outcomes."""
import argparse
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


MODES = ('full', 'prefix', 'attention', 'donor')
SEEDS = (11, 22, 33)
DOMAINS = {'all': lambda s: True, 'familiar': lambda s: s != '10', 'excluded': lambda s: s == '10'}


def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def first_difference(x, y):
    n = min(len(x), len(y))
    different = (x[:n] != y[:n]).reshape(n, -1).any(1)
    positions = np.flatnonzero(different)
    return int(positions[0]) if len(positions) else n


def top3(x):
    return np.argsort(-x, axis=1, kind='stable')[:, :3]


def partial_plan(x, y):
    return float(np.abs(x.astype('f') - y.astype('f')).max()) if len(x) else 0.


def audit_trial(z, mode, case, seed, protocol_digest, donors, masks):
    suite, task, init = case
    assert (str(z['suite']),int(z['task']),int(z['init'])) == case
    assert str(z['lock']) == protocol_digest
    steps = int(z['steps']); ticks = z['launch']; calls = len(ticks)
    assert np.array_equal(ticks, np.arange(0, steps, 10))
    assert int(z['success']) == int(z['clauses'][-1].all())
    assert z['proposal'].shape == (calls,20,7) and z['a'].shape == (steps,7)
    assert np.array_equal(z['a'],z['proposal'][np.arange(steps)//10,np.arange(steps)%10])
    selected = z['selected_slots']; att = z['decoder_attention']; rev = z['revision_rms']
    assert selected.dtype == np.bool_ and selected.shape == att.shape == rev.shape == (calls,11)
    assert np.isfinite(att).all() and np.isfinite(rev).all() and (att >= 0).all() and (rev >= 0).all()
    assert np.all(selected.sum(1) == {'full':11,'prefix':0,'attention':3,'donor':3}[mode])
    assert np.array_equal(z['memory'][:,-1], z['normal_current'].astype(z['memory'].dtype))
    assert z['source_full_plan'].shape == (calls,20,7)
    if mode == 'full':
        assert np.array_equal(z['source_full_plan'], z['proposal'])
    donor_ids = np.unique(z['donor_episode']); assert len(donor_ids) == 1
    donor_id = int(donor_ids[0]); entry = donors[donor_id]; source = masks[str(seed)][str(donor_id)]
    assert int(entry['task']) == int(source['task']) != int(z['task_index'])
    options=sorted(k for k,r in donors.items() if int(r['task'])!=int(z['task_index']))
    label=f'{suite}/{task}/{init}/{seed}'.encode()
    assert donor_id==options[int.from_bytes(hashlib.sha256(label).digest()[:8],'big')%len(options)]
    indices = np.searchsorted(source['ticks'], ticks, side='right')-1
    assert np.all(indices >= 0)
    donor_slots = np.asarray(source['slots'])[indices]
    donor_mask = np.zeros_like(selected); np.put_along_axis(donor_mask,donor_slots,True,axis=1)
    if mode == 'donor':
        assert np.array_equal(selected,donor_mask)
    # The native decoder ranks ties by the order of the archived historical slots.
    cutoff = np.sort(att,axis=1)[:,-3]
    if mode == 'attention':
        expected=np.zeros_like(selected); np.put_along_axis(expected,top3(att),True,axis=1)
        assert np.array_equal(selected,expected)
        attention_mask = selected
    else:
        attention_mask = np.zeros_like(selected); np.put_along_axis(attention_mask,top3(att),True,axis=1)
    revision_mask = np.zeros_like(selected);np.put_along_axis(revision_mask,top3(rev),True,axis=1)
    return dict(suite=suite,task=task,init=init,seed=seed,mode=mode,
                success=int(z['success']),steps=steps,calls=calls,
                donor_id=donor_id,donor_task=int(entry['task']),goal=str(z['task_name']),
                attention_donor_overlap=int((attention_mask&donor_mask).sum()),
                selected_revision_overlap=int((selected&revision_mask).sum()),
                selected_revision_sum=float(rev[selected].sum()),
                all_revision_sum=float(rev.sum()),
                attention_cutoff_ties=int(((att==cutoff[:,None]).sum(1)>1).sum()),
                revision_cutoff_ties=int(((rev==np.sort(rev,axis=1)[:,-3,None]).sum(1)>1).sum()),
                full_plan_max_abs=partial_plan(z['proposal'],z['source_full_plan']))


def common_inputs(a, b):
    n = min(len(a['a']),len(b['a']))
    cmd = first_difference(a['a'],b['a'])
    diffs = {k:first_difference(a[k],b[k]) for k in ('img','q','z')}
    # At tick t the state is read before executing action[t].
    expected = min(cmd+1,n); common = min(expected,*diffs.values())
    used = a['launch'][a['launch'] < common]//10
    latest = partial_plan(a['normal_current'][used],b['normal_current'][used])
    full_plan = partial_plan(a['source_full_plan'][used],b['source_full_plan'][used])
    alt_plan = partial_plan(a['proposal'][used],b['proposal'][used])
    assert latest == 0 and full_plan == 0
    return dict(first_command_difference=(cmd if cmd<n else None),matched_action_prefix=cmd,
                shorter_steps=n,common_observed_ticks=common,expected_common_observed_ticks=expected,
                first_observation_difference={k:(v if v<n else None) for k,v in diffs.items()},
                common_launches=len(used),latest_max_abs=latest,
                ordinary_proposal_max_abs=full_plan,intervened_plan_max_abs=alt_plan)


def panel(rows, left, right, keep):
    cases = [(k,v) for k,v in rows.items() if keep(k[0])]
    groups=defaultdict(list);by_seed=defaultdict(list); wins=losses=0
    for (suite,task,init,seed),conditions in cases:
        delta=conditions[left]['success']-conditions[right]['success']
        groups[suite,task].append(delta);by_seed[seed].append(delta)
        wins+=int(delta>0);losses+=int(delta<0)
    avg = np.array([np.mean(x) for x in groups.values()])
    boot = np.random.default_rng(3498).choice(avg,(10000,len(avg)),replace=True).mean(1)
    return dict(seeded_executions=len(cases),distinct_starts=len(cases)//3,tasks=len(groups),
                successes={m:sum(v[m]['success'] for _,v in cases) for m in (left,right)},
                left_only=wins,right_only=losses,delta=float(avg.mean()),
                task_interval=np.quantile(boot,[.025,.975]).tolist(),
                wins_minus_losses_by_seed={str(k):sum(v) for k,v in by_seed.items()},
                wins_minus_losses_by_task={f'{s}/{t}':sum(v) for (s,t),v in groups.items()})


def score(root):
    assert (root/'native.complete').exists()
    protocol=read(root/'protocol.json'); digest=sha(root/'protocol.json')
    assert set(protocol['modes'])==set(MODES) and set(protocol['seeds'])==set(SEEDS)
    cases={(c['suite'],c['task'],c['init']) for c in protocol['cases']}
    assert cases==set(itertools.product(('spatial','object','goal','10'),(2,8),(20,38)))
    assert {(s,t) for s,t,_ in cases}.isdisjoint({tuple(x) for x in protocol['parent_case_ids']})
    donors={int(row['id']):row for row in read(root/'donors/manifest.json')}
    assert len(donors)==30 and len({row['task'] for row in donors.values()})==30
    assert sha(root/'donors/manifest.json')==protocol['donors']
    design_path=next(p for p in (root.parent/'inputs/design.json',root/'inputs/design.json',
                                 root.parent.parent/'actor/inputs/design.json') if p.is_file())
    design=read(design_path)['splits']
    first={}
    for row in sorted(design['train'],key=lambda row:row['id']):
        first.setdefault(row['task'],row)
    assert {r['id'] for r in first.values()}==set(donors)
    assert set(donors).isdisjoint(r['id'] for part in ('validation','unseen') for r in design[part])
    for tag,rows0 in masks_by_seed(read(root/'donor_masks.json'),donors):
        assert all(v['ticks']==list(range(0,10*len(v['ticks']),10)) and
                   len(v['slots'])==len(v['ticks']) and
                   all(len(set(slot))==3 and all(i in range(11) for i in slot) for slot in v['slots'])
                   for v in rows0.values()),tag
    for s in SEEDS:
        assert sha(root/'models'/f'bidi_{s}.pt')==protocol['weights'][f'bidi_{s}']
    masks=read(root/'donor_masks.json')
    for row in donors.values():assert sha(root/'donors'/row['file'])==row['sha256']
    rows={}; evidence=[];pairs=[]; digests={};starts={}
    for suite,task,init in sorted(cases):
        for seed in SEEDS:
            key=(suite,task,init,seed); records={}; rows[key]={}
            for mode in MODES:
                file=root/'native'/f'{suite}_t{task:02d}_i{init:02d}_{mode}_{seed}.npz'
                with np.load(file,allow_pickle=False) as saved:
                    fields=('a','q','z','img','launch','proposal','memory','normal_current','source_full_plan',
                            'selected_slots','decoder_attention','revision_rms','donor_episode','start',
                            'steps','success','clauses','task_name','task_index','suite','task','init','checkpoint','lock')
                    z={k:saved[k] for k in fields}
                assert starts.setdefault(key[:3],z['start'].tolist())==z['start'].tolist()
                assert str(z['checkpoint'])==protocol['weights'][f'bidi_{seed}']
                row=audit_trial(z,mode,key[:3],seed,digest,donors,masks);records[mode]=z
                rows[key][mode]=row; evidence.append(row);digests[file.name]=sha(file)
            assert len({str(z['checkpoint']) for z in records.values()})==1
            assert len({r['donor_id'] for r in rows[key].values()})==1
            for left,right in itertools.combinations(MODES,2):
                stats=common_inputs(records[left],records[right])
                pairs.append(dict(suite=suite,task=task,init=init,seed=seed,left=left,right=right,**stats))
    assert len(digests)==len(list((root/'native').glob('*.npz')))==192 and len(starts)==16
    contrasts={f'{a}_vs_{b}':{part:panel(rows,a,b,keep) for part,keep in DOMAINS.items()}
               for a,b in [('full','prefix'),('attention','donor'),('attention','full'),('donor','full'),('attention','prefix'),('donor','prefix')]}
    save(root/'episode_digests.json',digests)
    slot_summary={}
    for mode in MODES:
        arm=[r for r in evidence if r['mode']==mode]; n=sum(r['calls'] for r in arm)
        slot_summary[mode]=dict(plans=n,attention_vs_source_age_overlap=sum(r['attention_donor_overlap'] for r in arm)/(3*n),
            mean_selected_source_top_revision_slots=sum(r['selected_revision_overlap'] for r in arm)/n,
            revision_mass_in_selected_slots=sum(r['selected_revision_sum'] for r in arm)/max(1e-12,sum(r['all_revision_sum'] for r in arm)),
            revision_ties=sum(r['revision_cutoff_ties'] for r in arm),attention_ties=sum(r['attention_cutoff_ties'] for r in arm))
    save(root/'scores.json',dict(native_paths=192,unique_physical_starts=16,unique_instructions=8,slot_summary=slot_summary,
        paired=contrasts,rows=evidence,prefixes=pairs,exact_reset_across_all_conditions=True,
        total_common_launches=sum(p['common_launches'] for p in pairs),
        common_observation_prefix_exact=sum(p['common_observed_ticks']==p['expected_common_observed_ticks'] for p in pairs),
        prefix_pairs=len(pairs),notes='Pairs include the six mode comparisons. The same native state may contribute to several comparisons. Three motor fits per physical start remain grouped by task in the interval. Top-revision overlap uses stable slot order to break ties.'))
    save(root/'verified.json',dict(protocol=digest,native_files=192,episode_digests=sha(root/'episode_digests.json'),
         scores=sha(root/'scores.json'),scorer=sha(Path(__file__)),camera_parity=sha(root/'parity.json'),
         donor_manifest=sha(root/'donors/manifest.json'),donor_masks=sha(root/'donor_masks.json'),
         donor_candidates=30,all_donors_source_only=True,independent_demo_design=sha(design_path)))


def masks_by_seed(bank,donors):
    assert set(bank)=={str(s) for s in SEEDS}
    for tag,rows in bank.items():
        assert {int(k) for k in rows}==set(donors)
        yield tag,rows


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);score(parser.parse_args().root)
