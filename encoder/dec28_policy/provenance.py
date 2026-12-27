"""Record public pretrained assets, exact source arrays and simulator/package versions."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        while data:=stream.read(2**20):h.update(data)
    return h.hexdigest()


def run(root):
    root=Path(root);anchor=Path('/workspace/aktok/tokenizer5/tok7_lang_fixed10')
    base=Path('/workspace/aktok/hf/hub/models--facebook--dinov2-base');snap=(base/'refs/main').read_text().strip()
    dino=base/'snapshots'/snap
    fixed=[*(anchor/p for p in ('log.json','model.pt','policy.pt','norm.npz')),dino/'config.json',
           Path('/workspace/aktok/multichunk/code/native_anchor.py'),Path('/workspace/encoder/tokenizer_train5.py')]
    weights=sorted(dino.glob('*.safetensors')) or sorted(dino.glob('*.bin'))
    if not weights:raise RuntimeError('DINO weights missing')
    fixed.extend(weights)
    spec=json.loads((root/'data/design.json').read_text())['splits']
    episodes={r['file'] for rows in spec.values() for r in rows}
    counts={k:len(v) for k,v in spec.items()}
    if counts!={'train':1183,'validation':131,'unseen':379} or len(episodes)!=1693:raise ValueError('Split changed')
    paths=[root/'data'/g/f for f in sorted(episodes) for g in ('episodes','predictive','straight')]
    with ThreadPoolExecutor(3) as io:keys=dict(zip([str(p.relative_to(root)) for p in paths],io.map(digest,paths)))
    sim=['/workspace/sim/venv/bin/python','-c',"import importlib.metadata as m,sys,json;print(json.dumps({'python':sys.version,'packages':{d.metadata.get('Name','?'):d.version for d in m.distributions()}}))"]
    native=json.loads(subprocess.check_output(sim,text=True))
    info=dict(dino_commit=snap,dependencies={str(p):digest(p) for p in fixed},python=sys.version,
              training_packages={k:importlib.metadata.version(k) for k in ('torch','numpy','transformers')},
              simulator=native,source_demo_counts=counts,source_feature_files=len(paths))
    out=root/'sources';out.mkdir(exist_ok=True)
    (out/'feature_hashes.json').write_text(json.dumps(keys,sort_keys=True,indent=1))
    (out/'runtime.json').write_text(json.dumps(info,sort_keys=True,indent=1))
    print('Verified source feature files',len(keys),'frozen DINO snapshot',snap)


if __name__=='__main__':run(sys.argv[1])
