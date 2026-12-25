"""Seal the corrective follow-up to the independent public motor noise audit."""
import argparse
from datetime import datetime,timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import numpy as np


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def seed(name,draw,ordinal):
    return int.from_bytes(sha256(f'expected-replacement/v1/{name}/{draw}/{ordinal}'.encode()).digest()[:8],'little')


def register(archive,root):
    spec=json.loads((archive/'full_chunks_dec25/foundation_scale/protocol.json').read_text())
    scale=archive/'full_chunks_dec25/foundation_scale'
    audit=archive/'foundation_redraw'
    fresh=json.loads((root/'fresh.json').read_text())
    excluded=set(json.loads((root/'excluded_episodes.json').read_text()))
    assert len(fresh)==80 and len({(w['episode'],w['frame']) for w in fresh})==80 and not excluded.intersection(w['episode'] for w in fresh)
    training=[w for w in spec['windows'] if w['split']=='train']
    val=[w for w in spec['windows'] if w['split']=='calibration']
    baseline=[w for w in training if w['level']==1]
    extra=[w for w in training if w['level']>1]
    # Round-robin increases coverage evenly across all original source tasks.
    rng=np.random.default_rng(140907);tasks=sorted({w['task'] for w in extra})
    pools=[[w for w in extra if w['task']==t] for t in tasks]
    for pool in pools:rng.shuffle(pool)
    extra=[row for group in zip(*pools) for row in group][:400]
    assert (len(baseline),len(extra),len(val))==(240,400,54)
    (root/'windows').mkdir(exist_ok=True);(root/'original').mkdir(exist_ok=True)
    for w in baseline+extra+val:
        key=w['name']+'.npz'
        for source,dest in [('windows','windows'),('costs','original')]:
            target=root/dest/key
            if not target.exists():os.link(scale/source/key,target)
        assert digest(root/'windows'/key)==w['sha256']
        w['original_sha']=digest(root/'original'/key)
    for w in fresh:
        assert w['sha256']==digest(root/'windows'/(w['name']+'.npz'))
    spec_out=dict(registered=datetime.now(timezone.utc).isoformat(),origin='Corrective hypothesis proposed after the independent 200-window public motor redraw and attribution were scored on 2026-12-25. This is a fresh, prospective follow-up; retain the initial null and original draw audit.',
            antecedent=digest(audit/'crossed_results.json'),source_spec=digest(scale/'protocol.json'),exclude=digest(root/'excluded_episodes.json'),
            source_action_std=spec['source_action_std'],query_offsets=spec['query_offsets'],train=baseline,breadth=extra,validation=val,test=fresh,
            budgets={'single':1440,'expected':3840,'breadth':3840},seeds=[11,22,33],optim='AdamW .0007 wd .003, 300 updates, batch 48; identical stream by seed within matched panels. Fit original action-cost plus soft target, standardized across baseline source windows. Original single-draw 54-window calibration, checkpoints at 50/150/300. Pool three seeds at deployment.',
            estimands='Task-macro normalized command-error savings for expected versus single, separately geometry and direct, averaged across two independent genuine held-out draws, paired 10-task bootstrap intervals; also vs same-motor-query breadth and fixed8. No test tuning. Blind predictions sealed before opening new test cost files.',
            source_hash={p.name:digest(p) for p in sorted((root/'code').glob('*')) if p.is_file()},
            seeds_by_name={w['name']:[[seed(w['name'],draw,n) for n in (0,1)] for draw in (1,2)] for w in baseline+fresh})
    write=root/'registration.json'
    if write.exists():raise ValueError('Study already registered')
    write.write_text(json.dumps(spec_out,sort_keys=True));print('Registered',digest(write),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('archive',type=Path);cli.add_argument('root',type=Path);a=cli.parse_args();register(a.archive,a.root)

