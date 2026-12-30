"""Keep the prespecified 16-start full-width versus narrow-width physical comparison immutable."""
import argparse
import json
from pathlib import Path

from audit import digest,write
from statistics import compare


def seal(path,payload):
    if path.exists():
        assert json.loads(path.read_text())==payload,path
    else:
        write(path,payload)


def run(root):
    records=[]
    for family in ('intact','bridge'):
        target=root/family/'final/2400'
        for mode in ('fixed','direct','turn'):
            tag=mode+'_11_live'
            subset=[]
            for p in sorted((target/'audits'/tag).glob('*.json')):
                row=json.loads(p.read_text())
                if row['task'] not in (0,4) or row['init'] not in (18,34):
                    continue
                row['path']=str((target/row['path']).resolve())
                row['tag']=family+'_'+tag
                subset.append(row)
            if len(subset)!=16:
                continue
            assert {(r['suite'],r['task'],r['init'])for r in subset}=={(s,t,i) for s in ('spatial','object','goal','10') for t in (0,4) for i in (18,34)}
            seal(target/'balanced_core'/(tag+'.json'),dict(family=family,mode=mode,seed=11,updates=2400,training_batch=2,
                 record_hashes={r['id']:r['sha256'] for r in subset},portions={r['id']:[r['success'],r['calls'],r['steps']] for r in subset},
                 official_goals=sum(r['success']for r in subset),paths=len(subset),source_lock=digest(target/'locks'/(tag+'.json'))))
            records.extend(subset)
    if len(records)!=96:
        return
    dest=root/'backbone_comparison'
    results={}
    for mode in ('fixed','direct','turn'):
        a=('intact_'+mode,'live');b=('bridge_'+mode,'live')
        results[mode]=compare(dest,records,a,b,lambda r:True,True)
    seal(dest/'matched16.json',dict(protocol=digest(root/'bridge_native_protocol.json'),cases=16,arms=6,
         qualification='All four suites, tasks 0 and 4, both official layouts 18/34. The image source, resolution, training minibatch size, 2400 updates and shared downstream policy initialization are matched. The backbone width/depth and necessarily corresponding source weights differ.',
         comparison=results))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
