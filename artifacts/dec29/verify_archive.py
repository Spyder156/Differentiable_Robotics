"""Verify durable artifacts before releasing a temporary research worker."""
import argparse
import hashlib
from pathlib import Path

def digest(p):
    value=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):value.update(chunk)
    return value.hexdigest()

def files(root,role):
    patterns={
        'vision':['*.json','models/*.*','conditioned/*.*','coverage_readers/*.*','native/*.npz','conditioned_native/*.npz','coverage_native/*.npz','code/*.py','*complete'],
        'clock':['*.json','*.npz','prefixes/*.npz','branches_train/*.npz','live/*.npz','models/*.*','code/*.py','*complete'],
        'recovery':['summary.json','cache/*.json','models/*.pt','models/*.json','code/*.py','study.complete']
    }
    found=set()
    for pat in patterns[role]:found.update(p for p in root.glob(pat) if p.is_file())
    if role=='vision':
        expected={'native':480,'conditioned_native':216,'coverage_native':216}
    elif role=='clock':expected={'live':192,'branches_train':64}
    else:expected={'cache':40,'models':18}
    for name,n in expected.items():
        ext='json' if role=='recovery' else 'npz'
        if len(list((root/name).glob('*.'+ext)))!=n:raise ValueError(('Incomplete archive',name,n))
    return sorted(found)

if __name__=='__main__':
    pp=argparse.ArgumentParser();pp.add_argument('root',type=Path);pp.add_argument('role');pp.add_argument('--check',type=Path)
    a=pp.parse_args()
    lines=[digest(f)+'  '+f.relative_to(a.root).as_posix() for f in files(a.root,a.role)]
    if a.check:
        if a.check.read_text().splitlines()!=lines:raise ValueError('Local archive differs from remote inventory')
        print('Verified',len(lines),'files')
    else:print('\n'.join(lines))
