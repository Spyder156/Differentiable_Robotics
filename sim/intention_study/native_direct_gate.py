"""Resolve the previously frozen selected-budget direct readouts against source-only model receipts."""
from pathlib import Path
import hashlib,json,time
R=Path('/workspace/intention_study');N=R/'native'
def main():
    seal=R/'direct/selected.json'
    while not seal.is_file() or len(list((N/'digests/warm_fixed_11_9600').glob('*.json')))<80:time.sleep(12)
    x=json.loads(seal.read_text());step=int(x['common_budget']);assert step in (1800,5400)
    spec=json.loads((N/'supplement.json').read_text());vs=[v for v in spec['variants'] if v['study']=='direct']
    for v in vs:
        m=R/'direct'/f"{v['kind']}_11_{step}.pt";sha=hashlib.sha256(m.read_bytes()).hexdigest();assert sha==x['sha256'][v['kind']]==json.loads(m.with_suffix('.json').read_text())['sha256'];v['budget']=step
    spec=dict(variants=vs,total=320,source_selector_sha256=hashlib.sha256(seal.read_bytes()).hexdigest());p=N/'direct_panels.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(spec,indent=2));tmp.replace(p)
if __name__=='__main__':main()
