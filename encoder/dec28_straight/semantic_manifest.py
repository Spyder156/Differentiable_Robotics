"""Define camera-only future mug identity targets from real native continuing outcomes."""
import json
from pathlib import Path
from train import atomic

def manifest(source,fresh,dst):
    out={}
    for split in ['train','validation']:
        rows=[json.loads(s) for s in (source/(split+'.jsonl')).read_text().splitlines()]
        group={}
        for r in rows:
            key=r['path'];item=group.setdefault(key,dict(path='source/'+Path(key).name,group=r['group'],bits=[0,0]));item['bits'][int(r['id'].endswith('_red'))]=r['continue_success']
        for item in group.values():
            bits=item.pop('bits');assert sum(bits)<=1;item['label']=1+bits.index(1) if any(bits) else 0
        out[split]=list(group.values())
    out['test']=[]
    for file in sorted(fresh.glob('n*.json')):
        r=json.loads(file.read_text());bits=list(map(int,r['success'][0]));assert sum(bits)<=1
        out['test'].append(dict(path='prospective/'+file.with_suffix('.npz').name,group=r['group'],condition=r['condition'],label=1+bits.index(1) if any(bits) else 0))
    assert [len(out[k]) for k in ('train','validation','test')]==[120,32,96]
    atomic(dst,out)
if __name__=='__main__':
    import sys
    manifest(*map(Path,sys.argv[1:]))

