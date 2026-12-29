"""Count independent task and case support for learning a reward-based clock or recovery motor."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from common import read, save, digest


def summarize(root):
    rows=read(root/'analysis/native_source_cases.json')
    source=read(root/'model/source_manifest.json')
    info={}
    for k,arms in {'act_query':['carry','early_refresh','late_refresh'],'reference_retry':['carry','early_retry','late_retry']}.items():
        states=[[int(r['arms'][a]['success']) for a in arms] for r in rows]
        supported=[r for r,v in zip(rows,states) if max(v)!=min(v)]
        info[k]=dict(arms=arms,also_informative_cases=[r['id'] for r in supported],count=len(supported),
            tasks=dict(Counter(r['task'] for r in supported)),conditions=dict(Counter(r['mode'] for r in supported)),
            carry=sum(v[0] for v in states),hindsight_ceiling=sum(max(v) for v in states),
            every_arm_failed=sum(max(v)==0 for v in states),every_arm_succeeded=sum(min(v)==1 for v in states))
    tasks={r['id']:r['task'] for r in rows};teaching={}
    for task in sorted(set(tasks.values())):
        chosen=[v for v in source['selected'] if tasks[v['id']]==task]
        teaching[task]=dict(branch_tapes=len(chosen),unique_starts=len({r['id'] for r in chosen}),
                            postfork_native_controls=sum(r['corrective_controls'] for r in chosen))
    rec=dict(physical_source=digest(root/'analysis/native_source_cases.json'),actor_source=digest(root/'model/source_manifest.json'),
             cases=len(rows),opportunity_trigger=dict(Counter(r['trigger'] for r in rows)),timing=info,corrective_motor=teaching)
    save(root/'analysis/source_support.json',rec)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('root',type=Path);summarize(p.parse_args().root)
