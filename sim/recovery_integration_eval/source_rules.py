"""Select fixed, observation-free plans using independent source outcomes only."""
import argparse
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from common import read,save,digest,paired

OPTIONS={'act_query':['carry','early_refresh','late_refresh'],'reference_retry':['carry','early_retry','late_retry']}


def best(rows,arms):
    counts={a:sum(r['arms'][a]['success'] for r in rows) for a in arms}
    return dict(choice=max(arms,key=lambda a:counts[a]),counts=counts,source_cases=len(rows))


def lock(root):
    p=root/'analysis/native_source_cases.json';rows=read(p)
    assert len(rows)==60 and len({r['task'] for r in rows})==6
    policies={}
    for key,arms in OPTIONS.items():
        policies[key]=dict(global_rule=best(rows,arms),by_task={t:best([r for r in rows if r['task']==t],arms) for t in sorted({r['task'] for r in rows})})
    src=root/'analysis/source_rules.json'
    receipt=dict(source_digest=digest(p),policy=policies)
    if src.exists():
        old=read(src);assert all(old.get(k)==v for k,v in receipt.items())
        receipt=old
    else:
        receipt['created_utc']=datetime.now(timezone.utc).isoformat()
        receipt['protocol_sha256']=digest(root/'analysis/plan_audit_protocol.json')
        save(src,receipt)
    print(digest(src))
    return receipt


def score(source,rows):
    out={}
    for typ in OPTIONS:
        f=source['policy'][typ];out[typ]={}
        for rule in ['global_rule','by_task']:
            acts=[f['global_rule']['choice'] if rule=='global_rule' else f['by_task'].get(r['task'],f['global_rule'])['choice'] for r in rows]
            chosen=[r['arms'][a] for r,a in zip(rows,acts)]
            out[typ][rule]=dict(choice_counts=dict(Counter(acts)),actual_calls=sum(v['calls'] for v in chosen),native_controls=sum(v['steps'] for v in chosen),
                                paired=paired([v['success'] for v in chosen],[r['arms']['carry']['success'] for r in rows],[r['task'] for r in rows]))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();lock(a.root)
