"""Independently rejoin every replay to its sealed schedule and verify the fixed-motor endpoint."""
import hashlib
import json

import numpy as np

from mirror import BASE, write


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    demo = BASE / 'demonstrations'
    folder = demo / 'literal_cross'
    load = lambda path: json.loads(path.read_text())
    summary = load(folder / 'summary.json')
    lock = load(folder / 'input_lock.json')
    assert summary['lock'] == digest(folder / 'input_lock.json')
    roster = load(demo / 'roster.json')['cases']
    assert lock['roster'] == digest(demo / 'roster.json')
    recorded = {}
    clocks = ('magnitude', 'magnitude_stop')
    for seed in summary['seeds']:
        path = folder / f'seed_{seed}.json'
        assert digest(path) == summary['inputs'][str(seed)]
        report = load(path)
        assert report['weights'] == lock['weights'][str(seed)] and report['seed'] == seed
        assert [{k:row[k] for k in roster[0]} for row in report['rows']] == roster
        refs = {}
        for clock in clocks:
            source = demo / f'{clock}_{seed}_9600.json'
            assert digest(source) == lock['schedules'][str(seed)][clock]
            refs[clock] = {row['episode']:row for row in load(source)['rows']}
        for row in report['rows']:
            differences = []
            for clock in clocks:
                reference = refs[clock][row['episode']]
                for motor in (*clocks,'fixed'):
                    crossed = row['crossed'][clock+'/'+motor]
                    assert crossed['own']['calls'] == len(reference['starts'])
                    for name in ('arm','jaw','combined'):
                        values = np.array(crossed['permutations'][name])
                        assert values.shape == (64,) and np.isfinite(values).all()
                        if clock == motor:
                            assert abs(crossed['own'][name]-reference['own'][name]) < 1e-6
                            assert abs(values[:8].mean()-reference['same_gaps'][name]) < 1e-6
                    if motor == 'fixed':
                        differences.append(crossed['own']['arm']-np.mean(crossed['permutations']['arm']))
            if row['split']=='unseen':
                recorded.setdefault(row['task'],[]).append((differences[0]-differences[1],row['ticks']))
    assert len(recorded) == 10 and all(len(values)==12 for values in recorded.values())
    per_task = [np.average([value for value,_ in values],weights=[weight for _,weight in values])
                for _,values in sorted(recorded.items())]
    frozen = summary['splits']['unseen']['recipients']['fixed']['credited_minus_stopped_placement']['arm']
    np.testing.assert_allclose(per_task,frozen['by_task'],atol=1e-12)
    assert abs(np.mean(per_task)-frozen['estimate'])<1e-12
    receipt = dict(summary_sha256=digest(folder/'summary.json'),input_sha256=summary['lock'],
                   seed_sha256=summary['inputs'],episodes_per_seed=len(roster),clocks=2,recipient_motors=3,
                   permutations=64,original_permutations_reproduced=8,excluded_instructions=10,
                   excluded_controls_per_seed=summary['splits']['unseen']['controls'],
                   fixed_motor_paired_effect=float(np.mean(per_task)),
                   tasks_favoring_credit=int(np.sum(np.array(per_task)<0)))
    write(folder/'verified.json',(json.dumps(receipt,indent=2)+'\n').encode())


if __name__=='__main__':
    run()
