"""Two complementary, identity-disjoint short-task folds; ledger fixed before simulation."""
import hashlib
import json
from pathlib import Path

SUITES = ('spatial', 'object', 'goal')
# Published LIBERO task order. Include distinct containers, drawer and shelf/bowl positions in each half.
HALF_A = {'spatial': (0, 3, 4, 7, 8), 'object': (0, 2, 4, 6, 8), 'goal': (0, 2, 3, 5, 8)}
TASK_INDEX = {'spatial': (34,37,38,35,31,32,30,33,36,39),
              'object': (24,22,26,23,21,28,27,25,29,20),
              'goal': (19,17,14,12,18,15,13,16,10,11)}
MODES = ('physical_fixed', 'physical_direct', 'physical_turn')
CONDITIONS = (('physical_fixed','fixed'), ('physical_direct','dynamic'), ('physical_turn','dynamic'), ('physical_turn','fixed'))
SEEDS = (11,22)
STEPS = 6000
BATCH = 20
SELECT = (1500,3000,4500,6000)
INIT = 27

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''): h.update(block)
    return h.hexdigest()

def write(path,data,immutable=False):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    text=json.dumps(data,sort_keys=True,indent=2)+'\n'
    if immutable and path.exists():
        assert text==path.read_text(),path
    else:
        part=path.with_suffix(path.suffix+'.part');part.write_text(text);part.replace(path)

def cases(fold):
    return [dict(suite=s,task=i,init=INIT,task_index_expected=TASK_INDEX[s][i],
                 exposure='familiar' if ((i in HALF_A[s]) == (fold==0)) else 'unseen')
            for s in SUITES for i in range(10)]

def register(root, source):
    parent=Path(source)
    raw=json.loads((parent/'data/multichunk/cache/manifest.json').read_text())
    for fold in range(2):
        c=cases(fold);source_ids=sorted(v['task_index_expected'] for v in c if v['exposure']=='familiar')
        manifest={'splits':{p:[v for v in raw['splits'][p] if v['task'] in source_ids] for p in ('train','validation')}}
        folder=root/f'fold{fold}';sub=folder/'data/multichunk/cache/manifest.json';write(sub,manifest,True)
        assert {r['task'] for rs in manifest['splits'].values() for r in rs}==set(source_ids)
        assert set(r['id'] for r in manifest['splits']['train']).isdisjoint(r['id'] for r in manifest['splits']['validation'])
        for key in ('inputs','data/encoder_v1c/features_all'):
            dest=folder/key;dest.parent.mkdir(exist_ok=True,parents=True)
            if not dest.exists(): dest.symlink_to((parent/key).resolve(),target_is_directory=True)
        write(folder/'protocol.json',dict(fold=fold,source_ids=source_ids,cases=c,modes=MODES,conditions=CONDITIONS,
            seeds=SEEDS,steps=STEPS,batch=BATCH,select=SELECT,manifest=sha(sub),full_parent_manifest=sha(parent/'data/multichunk/cache/manifest.json'),
            policy_cohort='All 30 suite task identities on one fixed native initialization. Fifteen per fold are withheld even from normalization and model selection. Source validation restricts episodes by exact training identity. All 30 are also source-trained positive controls in the complementary fold. Underlying pretrained visual encoder and language may already know these tasks.',
            geometry='Full 2304D learned visual path. Two launches per completed 12 controls. Fixed at 0/6. Dynamic second at 2,4,6,8,10. Same causal uniforms indexed by native task/start/block/phase. Whole-task success primary; true named held 25mm secondary.',
            budgets='Primary seed 11 on both folds. Secondary 22, only reported as a complete independent panel if all four conditions and all 30 tasks are present in each fold. Stop time 03:26 UTC. No expansion or warm starts based on test outcomes.',
            comparison='Task-cluster 95% paired intervals conditional on fitted folds/seeds. Source and withheld tasks compared within the same native states and identities across folds. Paired differences and every mismatch reported.'),True)

if __name__=='__main__':
    import sys
    register(Path(sys.argv[1]),Path(sys.argv[2]))
