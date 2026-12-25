"""Freeze the remaining eligible instruction names before the first LIBERO-90 outcome is observed."""
import argparse
import hashlib
import json
import re
from collections import Counter,defaultdict
from pathlib import Path
import os
import sys

os.environ.setdefault('LIBERO_CONFIG_PATH','/workspace/sim/cfg')
sys.path.insert(0,'/workspace/sim/LIBERO')
from libero.libero import benchmark,get_libero_path


def clean(s):
    return re.sub('[^a-z0-9 ]','',s.lower()).strip()


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def run(first,out):
    earlier=json.loads(first.read_text())
    seen={clean(r['instruction']) for r in earlier['instructions']}
    old=set(earlier['known_excluded'])
    suite=benchmark.get_benchmark_dict()['libero_90']()
    groups=defaultdict(list)
    for i in range(suite.get_num_tasks()):
        task=suite.get_task(i);key=clean(task.language)
        if key in seen or key in old:continue
        scene=re.match(r'(.*?_SCENE[0-9]+)_',task.bddl_file).group(1)
        file=Path(get_libero_path('bddl_files'))/task.problem_folder/task.bddl_file
        groups[key].append(dict(task=i,suite='90',scene=scene,instruction=task.language,
                               bddl_sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
    selected=[min(variants,key=lambda r:digest('variant/v1/'+r['bddl_sha256'])) for variants in groups.values()]
    selected.sort(key=lambda r:digest('full-aktok-dec25/order/'+r['instruction']))
    if len(selected)!=60 or len(seen)+len(selected)!=earlier['eligible']:
        raise ValueError('Unique-instruction universe changed')
    out.mkdir(parents=True,exist_ok=True)
    proto=dict(instructions=selected,prior_cohort=hashlib.sha256(first.read_bytes()).hexdigest(),
        unique_total=earlier['eligible'],eligible_remaining=60,excluded_project_instructions=sorted(old),
        scene_counts=dict(Counter(r['scene'] for r in selected)),modes=['geometry','free','fixed8'],
        native_panel=[dict(suite='90',task=r['task'],init=i) for i in (17,36) for r in selected],
        base_clock='Use the same source-frozen π0.5 demonstration-cost ensembles as the initial 12-task study.',
        endpoints=['paired goal completion on each entire 60-instruction wave','combined 72-instruction equal-weight result at identical initial-state indices',
                   'paired task and physical scene cluster intervals','native controls to termination and planner calls'])
    encoded=json.dumps(proto,sort_keys=True)
    file=out/'protocol.json'
    if file.exists() and file.read_text()!=encoded:raise ValueError('Frozen cohort drift')
    file.write_text(encoded)
    print('Registered',len(selected),'instructions in',len(proto['scene_counts']),'scenes',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('first',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();run(a.first,a.out)
