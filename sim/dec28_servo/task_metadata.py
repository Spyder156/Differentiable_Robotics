"""Identify task aliases and reused scene families without exposing identity to controllers."""
import json,os,re,sys
from pathlib import Path
from hashlib import sha256
os.environ.setdefault('LIBERO_CONFIG_PATH','/workspace/sim/cfg');sys.path.insert(0,'/workspace/sim/LIBERO')
from libero.libero import benchmark,get_libero_path

def clean(s):return ' '.join(re.sub(r'[^a-z0-9 ]','',s.lower()).split())

tasks={}
for tag in ['spatial','object','goal','10','90']:
    suite=benchmark.get_benchmark_dict()['libero_'+tag]()
    for i in range(suite.get_num_tasks()):
        t=suite.get_task(i);p=Path(get_libero_path('bddl_files'))/t.problem_folder/t.bddl_file
        scene=re.match(r'(.+?_SCENE\d+)_',p.name)
        tasks[f'{tag}:{i}']=dict(instruction=t.language,normalized=clean(t.language),scene=scene.group(1) if scene else t.problem_folder,
                                 filename=p.name,bddl_sha=sha256(p.read_bytes()).hexdigest())
source=[v for k,v in tasks.items() if k.split(':')[0] in ('spatial','object','goal')]
for r in tasks.values():
    r['instruction_also_in_source']=any(o['normalized']==r['normalized'] for o in source)
    r['bddl_bytes_also_in_source']=any(o['bddl_sha']==r['bddl_sha'] for o in source)
Path(sys.argv[1]).write_text(json.dumps(tasks,indent=2))
