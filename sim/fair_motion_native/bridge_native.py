"""Use the same canonical native actor and all matched source/target cases for the 112px capacity bridge."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import supplement
import pixel_actor

prior=sys.modules.get('model');sys.modules['model']=pixel_actor
try:from bridge import BridgePolicy
finally:
    if prior is None:sys.modules.pop('model',None)
    else:sys.modules['model']=prior


def main(a):
    root=a.root;entry=json.loads((root/'supplement_protocol.json').read_text())
    assert entry['bridge_model_sha256']==hashlib.sha256((root/'code/bridge.py').read_bytes()).hexdigest()
    spec=json.loads((root/'protocol.json').read_text());small=[c for c in spec['final']['cases']if c['task']in(0,4)];assert len(small)==16 and {c['init']for c in small}=={18,34}
    def enrollment(_,spec,cover):
        for group,cases in [('bridge/qualification/2400',cover['qualification_cases']),('bridge/final/2400',small)]:
            for mode in ('fixed','direct','turn'):
                yield mode,[(group,f'{mode}_11_live','live',c)for c in cases]
    supplement.IntactPolicy=BridgePolicy;supplement.plans=enrollment;a.study='intact';supplement.run(a)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path);p.add_argument('--study');p.add_argument('--name')
    for k in ('width','port','until'):p.add_argument('--'+k,type=int,required=True)
    main(p.parse_args())
