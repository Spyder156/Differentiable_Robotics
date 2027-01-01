"""Prospectively fix one new physical placement for each of the other 32 instructions."""
import hashlib
import json
from native_roster import H,SUITES,stable


def main():
    n=H/'native'
    training=json.loads((H/'no_prior/selected.json').read_text())
    candidates=(2,20,40,44)
    excluded={int(v['layout']) for group in ['nominal','source_reward'] for v in json.loads((n/'roster.json').read_text())[group]}
    excluded.update((6,7,8,11,21,32,35,37,39,48))
    assert excluded.isdisjoint(candidates)
    rows=[]
    for suite in SUITES:
        eligible=sorted((t for t in range(10) if t not in (0,4)),key=lambda t:stable(('prior-confirmation-1',suite,t)))
        for i,task in enumerate(eligible):
            layout=candidates[i%len(candidates)]
            rows.append(dict(id=f'{suite}_t{task:02d}_i{layout:02d}',suite=suite,task=task,layout=layout,
                source_reward_task=suite!='10' and task<6,actor_training_scope='unseen-long' if suite=='10' else 'familiar-short'))
    rows.sort(key=lambda c:stable(('prior-confirmation-order-1',c['id'])))
    variants=[dict(tag=f'confirm_{mode}_{seed}_1800',study='no_prior',condition=mode,seed=seed,
                   kind='intention',schedule='fixed',budget=1800,checkpoint_sha256=training['weights'][f'{mode}_{seed}'],
                   cases=[c['id'] for c in rows]) for seed in (11,22,33) for mode in ('normal','removed')]
    body=dict(cases=rows,variants=variants,expected=192,source_selection_sha256=hashlib.sha256((H/'no_prior/selected.json').read_bytes()).hexdigest(),
              pilot_roster=hashlib.sha256((n/'no_prior/roster.json').read_bytes()).hexdigest(),
              status='Independent, prospectively registered after the original 96-case pilot outcomes. Target composition excludes all eight pilot instruction identities. Twenty-four short instructions appeared in motor demonstrations; eight long did not. Historical exposure of layouts in unrelated experiments is possible.',
              assignment='Within each of four suites sort the eight eligible instruction IDs by SHA256 of the Python tuple (prior-confirmation-1,suite,task). In that order assign official initializations 2,20,40,44,2,20,40,44. Shuffle only acquisition order with a second fixed SHA key. The same six frozen weight digests, fixed10 cadence, full public live actor API, simulator, official endpoint and 220/280/300/520 ceilings as the pilot. Count all enrolled cases. No target-dependent stopping or tuning.',
              estimates='Report separately from the motivating pilot. Whole task goals, actual query/command exposure and bilateral named held lifts. Paired 10,000-replicate multiway instruction/seed bootstrap overall and within each suite; no pooled-pilot efficacy headline.')
    dest=n/'no_prior_confirmation/roster.json';dest.parent.mkdir(parents=True,exist_ok=True)
    data=(json.dumps(body,sort_keys=True,indent=2)+'\n').encode()
    if dest.exists():assert dest.read_bytes()==data
    else:dest.write_bytes(data)
    print(len(rows),len(variants),hashlib.sha256(data).hexdigest())


if __name__=='__main__':main()
