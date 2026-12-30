"""Track physical task progress before an official whole-goal success or timeout."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from audit import write


STAGES = ('final/9600', 'native_rate/final/9600', 'rate_replication/final/9600')
EVENTS = ('named_target', 'touched_target', 'grasped_target', 'lifted_target', 'new_clause_ever',
          'new_clause_at_end', 'goal', 'any_clause_already_true', 'failed_after_target_lift')


def measure(path, audited):
    with np.load(path) as tape:
        clauses=tape['clauses']
        names=json.loads(str(tape['goals']))
        assert clauses.shape==(audited['steps']+1,len(names)) and clauses.dtype==bool
        requested=tape['terminals'].astype(int)
        touches=bool(len(requested) and tape['finger'][:,requested].any())
        newly=clauses & ~clauses[0]
        first=np.flatnonzero(newly.any(axis=1))
        return dict(id=audited['id'],tag=audited['tag'],exposure=audited['exposure'],
                    task=str(tape['task_name']),named_target=bool(len(requested)),touched_target=touches,
                    grasped_target=bool(audited['grasp']),lifted_target=bool(audited['lift']),
                    needs_at_start=int((~clauses[0]).sum()),any_clause_already_true=bool(clauses[0].any()),
                    new_clause_ever=bool(len(first)),new_clause_at_end=bool(newly[-1].any()),
                    first_new_clause_tick=int(first[0]) if len(first) else None,
                    reached_clauses=[n for n,occurred in zip(names,newly.any(axis=0)) if occurred],
                    retained_clauses=[n for n,occurred in zip(names,newly[-1]) if occurred],
                    goal=bool(audited['success']),failed_after_target_lift=bool(audited['lift'] and not audited['success']),
                    sha256=audited['sha256'])


def run(root):
    dest=root/'native_goal_progress.json'
    old=json.loads(dest.read_text()).get('cohorts',{}) if dest.exists() else {}
    cohorts={}
    for stage in STAGES:
        directory=root/stage
        old_rows=old.get(stage,{}).get('rows',{})
        rows={}
        by_policy=defaultdict(list)
        for file in sorted(directory.glob('audits/*_live/*.json')):
            relative=file.relative_to(directory/'audits').as_posix()
            audit=json.loads(file.read_text())
            record=old_rows.get(relative,{})
            if record.get('sha256')!=audit['sha256']:
                record=measure(directory/audit['path'],audit)
            rows[relative]=record
            mode=record['tag'].rsplit('_',2)[0]
            by_policy[mode,record['exposure']].append(record)
        if rows:
            summary={}
            for (mode,exposure),records in by_policy.items():
                summary.setdefault(mode,{})[exposure]=dict(n=len(records),**{event:sum(r[event] for r in records) for event in EVENTS})
            cohorts[stage]=dict(policies=summary,rows=rows)
    write(dest,dict(definition='Native target touch requires contact with a finger pad. Grasp and held lift refer to a named requested free object and 25 mm of height gain. Some instructions target articulated fixtures with no named free object. An official predicate counts as newly reached only if it was false at native reset, even when another predicate started true. Multiple predicates need not be true simultaneously to count as new progress. Official success requires all terminal predicates simultaneously. Target identities and all physical predicates are used only for scoring.',cohorts=cohorts))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('native',type=Path)
    run(p.parse_args().native)
