"""Publish exact paired coverage across the registered physical cohorts at a fixed cutoff."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
from analyze import read,unit
from monitor import write
from supervise import condition,SEEDS


METHODS={'natural':('native','normal'),'fixed':('fixed10','normal'),'adaptive':('quota40','normal'),
         'exogenous':('phase_random','normal'),'zero':('fixed10','zero'),'previous':('fixed10','previous')}


def summarize(root):
    analysis=root/'analysis';available={seed:{method:set() for method in METHODS} for seed in SEEDS};n=0
    blocks={}
    for manifest,shadow in [('shadow/all',True),('wave2',False),('wave3',False)]:
        rows=read(root/'protocol'/(manifest+'.jsonl'));n+=len(rows);blocks[manifest]=len(rows)
        for seed,arms in available.items():
            for method,values in arms.items():
                tag=('shadow_' if shadow else '')+condition('geometry',seed,*METHODS[method])
                for r in rows:
                    stem=f"{r['suite']}_t{r['task']:02d}_i{r['init']:02d}";d=root/'native/test'/tag
                    record=d/'rows'/(stem+'.json')
                    if record.is_file():
                        meta=json.loads(record.read_text())
                        if (root/meta['trace_path']).is_file():values.add(unit(r))
    per_seed={s:set.intersection(*v.values()) for s,v in available.items()}
    complete=[label for label in ('control_pilot','whole_control_s11','whole_control_s11_s22','whole_control_panel')
              if (analysis/label/'outcomes.json').is_file()]
    return dict(archived_utc=datetime.now(timezone.utc).isoformat(),deadline_utc='2026-12-25T17:30:00Z',registered_physical_units=n,
                source_blocks=blocks,complete_published_comparisons=complete,
                complete_six_arm_units_per_seed={s:len(v) for s,v in per_seed.items()},
                units_with_every_arm_and_all_three_seeds=len(set.intersection(*per_seed.values())),
                rows_present_per_seed_and_arm={s:{n:len(v) for n,v in arms.items()} for s,arms in available.items()},
                scope='The registered 100-start pilot and full 160-start panels are nested. The raw intersection can contain additional hardware-specific partial waves; scientific estimates are published only for complete declared cohorts.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--final',action='store_true');a=p.parse_args()
    r=summarize(a.root)
    if a.final:
        if datetime.now(timezone.utc)<datetime.fromisoformat(r['deadline_utc']):raise ValueError('Physical cutoff has not elapsed')
        write(a.root/'analysis/closing.json',r)
    print(json.dumps(r,indent=2))
