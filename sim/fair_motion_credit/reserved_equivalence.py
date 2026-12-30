"""Separate true on-policy learning from repeated physical deployment of identical parameters."""
from collections import defaultdict
import json

import numpy as np
import torch

from equivalent import state_hash
from protocol import ROOT,digest,record


def audit(target):
    freeze=target/'ready.json';manifest=json.loads(freeze.read_text())
    groups=defaultdict(list)
    for tag,expected in manifest['assets'].items():
        if tag.startswith('initial_'):
            model=ROOT/'models'/('joint_binary_'+tag.removeprefix('initial_')+'_11.pt')
        else:
            model=ROOT/'onpolicy/models'/(tag+'_11.pt')
        assert digest(model)==expected
        checkpoint=torch.load(model,map_location='cpu',weights_only=True)
        groups[checkpoint['mode']+'/'+state_hash(checkpoint['state'])].append(tag)
    record(target/'executable_equivalence.json',dict(groups=dict(groups),input=digest(freeze),
           distinct=len(groups),conditions=len(manifest['assets'])),True)
    if not (target/'summary.json').is_file():
        return
    same={}
    for names in groups.values():
        if len(names)<2:
            continue
        for tag in names[1:]:
            rows=[]
            for p in sorted((target/names[0]).glob('*.npz')):
                with np.load(p)as a,np.load(target/tag/p.name)as b:
                    checks={k:bool(np.array_equal(a[k],b[k]))for k in
                            ('start','front_hash','wrist_hash','q','prev','launch','proposal','a','end','success')}
                    rows.append(dict(id=p.stem,**checks))
            assert len(rows)==16
            same[tag+'_vs_'+names[0]]=dict(n=len(rows),component_matches={k:sum(r[k]for r in rows)for k in checks},rows=rows)
    record(target/'repeated_policy.json',dict(parameter_identity=digest(target/'executable_equivalence.json'),physical_replays=same))


if __name__=='__main__':
    audit(ROOT/'onpolicy/confirmation')
