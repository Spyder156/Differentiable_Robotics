"""Hash the public model, installed native physics code, assets and compact policy anchor."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

SCOPES={
    'libero':'sim/LIBERO',
    'robosuite':'sim/venv/lib/python3.8/site-packages/robosuite',
    'mujoco':'sim/venv/lib/python3.8/site-packages/mujoco',
    'dino':'aktok/hf/hub/models--facebook--dinov2-base/snapshots/f9e44c814b77203eaa57a6bdbbd535f21ede1415',
    'anchor':'aktok/tokenizer5/tok7_lang_fixed10',
    'encoder':'encoder',
    'native_config':'sim/cfg',
    'tasks':'aktok/tasks.json',
    'task_features':'aktok/text_clip.npz',
}
EXCLUDE={'.git','.ssh','.aws','__pycache__','.pytest_cache'}


def filehash(path):
    h=sha256()
    with path.open('rb') as f:
        while True:
            chunk=f.read(2**20)
            if not chunk:break
            h.update(chunk)
    return h.hexdigest()


def measure(root):
    result={}
    for name,partial in SCOPES.items():
        base=root/partial
        if not base.exists():raise FileNotFoundError(base)
        paths=sorted(base.rglob('*')) if base.is_dir() else [base]
        result[name]={}
        for path in paths:
            if not path.is_file():continue
            rel=path.relative_to(base) if base.is_dir() else Path(path.name)
            if set(rel.parts)&EXCLUDE or path.name.startswith('.env') or path.suffix in {'.pyc','.key'}:continue
            result[name][str(rel)]=filehash(path)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path);p.add_argument('--compare',type=Path);p.add_argument('--root',type=Path,default=Path('/workspace'))
    a=p.parse_args();got=measure(a.root)
    a.out.write_text(json.dumps(got,sort_keys=True))
    if a.compare:
        source=json.loads(a.compare.read_text())
        diffs={}
        for name,files in source.items():
            other=got[name]
            diffs[name]=dict(changed=sorted(k for k,v in files.items() if k in other and other[k]!=v),
                missing=sorted(set(files)-set(other)),added=sorted(set(other)-set(files)),same=sum(v==other.get(k) for k,v in files.items()))
        a.out.with_name('scope_comparison.json').write_text(json.dumps(diffs,indent=2))
        for name,d in diffs.items():print(name,'same',d['same'],'changed',len(d['changed']),'missing',len(d['missing']),'added',len(d['added']))


if __name__=='__main__':main()
