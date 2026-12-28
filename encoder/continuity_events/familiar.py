"""Secondary episode holdout sealed after observing the new-instruction transition floor."""
import json,os,sys
from pathlib import Path
from core import sha,write
def prepare(root):
    r=root/'familiar';d=r/'data';d.mkdir(parents=True,exist_ok=True);code=r/'code';code.mkdir(exist_ok=True)
    orig=json.loads((root/'data/design.json').read_text());groups={}
    for row in orig['splits']['train']:groups.setdefault(row['task'],[]).append(row)
    import hashlib
    exclusion={row['id'] for t,records in groups.items() for row in sorted(records,key=lambda r:hashlib.sha256(f"continuity-unseen-familiar-v1/{r['id']}".encode()).digest())[:5]}
    splits={'train':[x for x in orig['splits']['train'] if x['id'] not in exclusion],'validation':orig['splits']['validation'],'unseen':[x for x in orig['splits']['train'] if x['id'] in exclusion]}
    assert len(splits['unseen'])==150 and len(splits['train'])==1033 and not ({v['id'] for v in splits['train']}&exclusion)
    design=dict(orig,splits=splits,source_design=sha(root/'data/design.json'),excluded_from_new_supervised_fit=sorted(exclusion))
    if (d/'design.json').exists():assert json.loads((d/'design.json').read_text())==design
    else:write(d/'design.json',design)
    for n in ('episodes','text_clip.npz','tasks.json','projections.npz'):
        if not (d/n).exists():(d/n).symlink_to(root/'data'/n)
    for n in ('core.py','metrics.py','test.py','fit.py'):
        if not (code/n).exists():(code/n).symlink_to(root/'code'/n)
    statement=(root/'code/PROTOCOL.md').read_text()+'\nSecondary familiar-instruction holdout. Initiated after the ten new instructions showed a directional event floor, before scoring this fold. Omit the first five source episodes per instruction in SHA-256 order using continuity-unseen-familiar-v1/episode_id. Fit every policy and its standardization from scratch on the remaining 1,033 labeled episodes. Retain the original disjoint source validation, optimizer, event score and all 39 comparisons. Score clean episodes and a matched two-tick sensor delay over all 150 removed episodes of 30 familiar instructions. Earlier full-source models and the original source-fit frozen projection had exposure to these archive episodes. Prior supervised model weights are never reused for this fold.\n'
    (code/'PROTOCOL.md').write_text(statement)
    write(r/'split_lock.json',dict(source=sha(root/'data/design.json'),new=sha(d/'design.json'),preregistered_evaluation=sha(code/'PROTOCOL.md'),heldout_ids=sorted(exclusion),source_function=sha(Path(__file__))))
if __name__=='__main__':prepare(Path(sys.argv[1]))
