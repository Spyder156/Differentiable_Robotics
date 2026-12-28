"""Register the complete paired deployment without reading simulator task outcomes."""
import argparse
import hashlib
import json
from pathlib import Path

PHASES=('frozen','joint')
KINDS=('fixed','direct','geometry')
SEEDS=(11,22,33)
SUITES={'spatial':[0,7],'object':[0,7],'goal':[0,7],'10':list(range(10))}
HORIZONS={'spatial':220,'object':280,'goal':300,'10':520}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while b:=f.read(1024*1024):h.update(b)
    return h.hexdigest()

def save(path,obj):
    tmp=path.with_suffix('.part');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False));tmp.replace(path)

def register(root):
    root.mkdir(parents=True,exist_ok=True)
    rows=[dict(suite=s,task=t,init=i,cohort='withheld' if s=='10' else 'source',horizon=HORIZONS[s]) for i in (5,46) for s,ids in SUITES.items() for t in ids]
    design=dict(cases=rows,seeds=SEEDS,kinds=KINDS,phases=PHASES,n=18*len(rows),source_tasks=6,withheld_tasks=10,distinct_starts=32,
        budget='Two independently issued plans per full 24 native controls, with no truncation for success except native terminal signal. Fixed 12 or causal trained hazard at phases 6–18. Previous command is the actual applied action. Each method runs the full native episode from a fresh reset; only simulator returns determine task completion.',
        primary='Within each cohort: individual-seed and 3-seed-average success; joint-minus-frozen comparisons by head, and geometry-minus-fixed/direct within each phase. Paired hierarchical task-resampling 95% descriptive intervals over six or ten instructions. Report outcome changes both directions. Retain all complete and failed attempts and exact initial fingerprint, RGB, times, actions, query count and task language. Diagnostic representation and action checks use saved demonstration inputs, available at native execution before its motor is enabled.',
        exposure='The source task IDs occur in training; both native starts are distinct from the previous path-demo panel at 7/39. The ten withheld task IDs were excluded from the supervised pixel continuation and older source motor fit. Other historical studies and the unsupervised/pretrained backbones may already have seen these instructions or their scenes.',
        vision='Frozen camera retains original INERTIA DINO block 12 and heads; joint uses checkpoint-specific last block, LayerNorm, grid and CLS heads. First 11 blocks run original BF16 DINO and round the hidden input to FP16, matching saved training caches. Bicubic PIL 224, rotated observed exterior RGB, no simulator target or wrist input. Matched per network type and seed camera/action parity on five prespecified saved windows (three source, two held-out).',
        outputs='Lossless native 256x256 exterior views every 8 native controls plus terminal image; action, measured state, turn and issue timeline at every tick, independent physical reset for every variant.')
    path=root/'native_protocol.json'
    if path.exists():assert json.loads(path.read_text())==json.loads(json.dumps(design))
    else:save(path,design)
    print(sha(path),design['n'],flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('root',type=Path);register(a.parse_args().root)
