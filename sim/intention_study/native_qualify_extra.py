"""Publish each outcome-independent exposure roster when its sibling source models have both sealed."""
import json,time,os
from pathlib import Path
R=Path('/workspace/intention_study');N=R/'native'
pre=json.loads((N/'weight_panels.json').read_text());post=json.loads((N/'return_panels.json').read_text());variants=post['variants']
while True:
    ready=[v for v in variants if (R/v['model_path']).with_suffix('.json').is_file() and all((R/p).is_file() for p in v['required_siblings'])]
    updated=dict(variants=pre['variants']+ready);file=N/'secondary.json';tmp=file.with_suffix('.next');blob=json.dumps(updated)
    if not file.exists() or json.loads(file.read_text()).get('variants')!=updated['variants']:tmp.write_text(blob);tmp.replace(file)
    if len(ready)==len(variants):break
    time.sleep(7)
