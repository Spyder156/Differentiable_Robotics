"""Keep all outputs of the first unequal source cohort intact before paired recollection."""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path


ARMS=("native_return","geometry_return")
TAG="step000128"


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def read(p):
    return json.loads(p.read_text())


def write(p,data):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.partial')
    tmp.write_text(json.dumps(data,indent=2)+'\n')
    tmp.replace(p)


def link_or_copy(src,dst):
    try:
        os.link(src,dst)
    except OSError:
        shutil.copy2(src,dst)


def preserve(root):
    archive=root/'unmatched_source'/TAG
    seal=archive/'preservation.json'
    if seal.exists():
        return read(seal)
    for arm in ARMS:
        old=archive/'return_evidence'/arm
        live=root/'return_evidence'/arm/TAG
        if not old.exists():
            if arm=='geometry_return':
                assert (live/'eligibility_review.json').exists()
                assert len(list((live/'batch1').glob('*_i*.json')))+len(list((live/'batch1/withheld').glob('*.json')))==20
            else:
                assert len(read(live/'verified.json')['updates'])==2
            old.parent.mkdir(parents=True,exist_ok=True)
            live.rename(old)
        live.mkdir(parents=True,exist_ok=True)
        shared=live/'batch0'
        if not shared.exists():
            shutil.copytree(old/'batch0',shared,copy_function=link_or_copy)
        for p in old.glob('ten_euler_parity.json'):
            if not (live/p.name).exists(): link_or_copy(p,live/p.name)
    package=root/'outputs/native_return'/TAG
    original=archive/'original_conventional_package'
    if not original.exists(): package.rename(original)
    missing=[f.stem for f in sorted((archive/'return_evidence/geometry_return/batch1/withheld').glob('*.json'))]
    assert missing
    manifest={}
    for p in sorted(archive.rglob('*')):
        if p.is_file() and p!=seal:manifest[str(p.relative_to(archive))]=sha(p)
    record=dict(old_conventional_package_sha256=sha(original/'receipt.json'),
                missing_before_any_action=missing,files=manifest,
                retained_group0={a:read(archive/'return_evidence'/a/'batch0/update.json')['after'] for a in ARMS})
    write(seal,record)
    return record


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    a=p.parse_args()
    r=preserve(a.root)
    print('preserved',len(r['files']),r['missing_before_any_action'],r['old_conventional_package_sha256'])
