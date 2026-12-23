"""Run in the LIBERO simulator venv before the offline grasp probe."""
import json
from pathlib import Path
import sys
sys.path.insert(0,'/workspace/sim/LIBERO')
from libero.libero import benchmark

mapping={}
for name in ('spatial','object','goal','10'):
    tasks=benchmark.get_benchmark_dict()['libero_'+name]()
    for i in range(tasks.n_tasks):
        mapping[f'{name}_{i}']=tasks.get_task(i).language
Path(sys.argv[1]).write_text(json.dumps(mapping))
