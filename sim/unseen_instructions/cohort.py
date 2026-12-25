"""Select unused LIBERO-90 instructions with one task per scene before examining any outcome."""
import argparse
from collections import defaultdict
from itertools import combinations
import hashlib
import json
import os
from pathlib import Path
import re
import sys

os.environ.setdefault('LIBERO_CONFIG_PATH','/workspace/sim/cfg')
sys.path.insert(0,'/workspace/sim/LIBERO')
from libero.libero import benchmark,get_libero_path


def clean(s):
    return re.sub('[^a-z0-9 ]','',s.lower()).strip()


def order(s):
    return hashlib.sha256(('aktok-unseen-instructions-251225/'+s).encode()).hexdigest()


def run(out):
    original=json.loads(Path('/workspace/aktok/tasks.json').read_text())
    known={clean(s) for s in original.values()};suite=benchmark.get_benchmark_dict()['libero_90']()
    groups=defaultdict(list);used=set()
    for tid in range(suite.get_num_tasks()):
        task=suite.get_task(tid);instruction=clean(task.language)
        if instruction in known:continue
        used.add(instruction)
        name=task.bddl_file;scene=name.split('_SCENE')[0]
        if scene not in ('KITCHEN','LIVING_ROOM','STUDY'):continue
        match=re.match(r'(.*?_SCENE[0-9]+)_',name)
        if not match:raise ValueError(name)
        bddl=Path(get_libero_path('bddl_files'))/task.problem_folder/task.bddl_file
        groups[scene].append(dict(suite='90',task=tid,instruction=task.language,scene=match[1],
                                 bddl_sha256=hashlib.sha256(bddl.read_bytes()).hexdigest()))
    selection=[]
    for category in ('KITCHEN','LIVING_ROOM','STUDY'):
        ranked=sorted(groups[category],key=lambda r:(order(r['instruction']),r['scene'],r['task']))
        earlier={clean(r['instruction']) for r in selection}
        for pick in combinations(ranked,4):
            names={clean(r['instruction']) for r in pick}
            if len(names)==4 and not names & earlier and len({r['scene'] for r in pick})==4:
                selection.extend(pick)
                break
        else:raise ValueError('Insufficient distinct scenes and instructions in '+category)
    out.mkdir(parents=True,exist_ok=True)
    proto=dict(instructions=selection,modes=['geometry','free','fixed8'],
        native_panel=[dict(suite='90',task=r['task'],init=i) for i in (17,36) for r in selection],
        base_clock='Use the already registered foundation_clock demonstration-cost ensemble without any LIBERO-90 data in fitting or selection.',
        split='Twelve novel instructions drawn before policy evaluation, four distinct scene names in each of three scene categories.',
        eligible=len(used),known_excluded=sorted(known))
    p=out/'protocol.json';encoded=json.dumps(proto,sort_keys=True)
    if p.exists() and p.read_text()!=encoded:raise ValueError('External task cohort changed')
    p.write_text(encoded);print([(r['task'],r['scene'],r['instruction']) for r in selection],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
