"""Freeze all twin policies and both native recovery executors before replay."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read(p):
    return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]


def seal(folder, out):
    test=read(folder/'test.jsonl')
    ids=[r['id'] for r in test]
    assert len(ids)==len(set(ids))==96
    result={}
    names=[s+'_'+m+'_both' for s in ('raw','inertia','relation') for m in ('geometry','value')]
    names+=['relation_detached_both','none_value_proprio']
    digests={}
    for name in names:
        source=folder/'decisions'/(name+'_b50.jsonl')
        policy=read(source);by_id={r['id']:r for r in policy}
        assert set(by_id)==set(ids)
        result[name]=[bool(by_id[s]['replan']) for s in ids]
        # Separate, non-deployable, exactly matched resource diagnostic.
        top=sorted(ids,key=lambda s:(-by_id[s]['score'],hashlib.sha256(s.encode()).hexdigest()))[:48]
        result[name+'_exact48']=[s in top for s in ids]
        digests[source.name]=hashlib.sha256(source.read_bytes()).hexdigest()
    result['continue']=[False]*len(ids)
    result['always_retry']=[True]*len(ids)
    result['goal_red_only']=[s.endswith('_red') for s in ids]
    result['goal_white_only']=[s.endswith('_white') for s in ids]
    rng=np.random.default_rng(5381);order=rng.permutation(len(ids))[:48]
    result['random48']=[i in order for i in range(len(ids))]
    targets=read(folder/'visual_targets.jsonl')
    assert {r['id'] for r in targets}==set(ids) and len(targets)==96
    with out.open('x') as f:
        json.dump(dict(rows=test,policies=result,targets=targets,source_sha256=digests),f)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();seal(a.folder,a.out)
