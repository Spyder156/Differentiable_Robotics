"""Remove execution-phase coverage as a confound, before fitting any stop rule."""
import sys
from pathlib import Path
import torch
import study
import conditioned
root=Path(sys.argv[1])
torch.set_num_threads(1)
ds=study.Episodes(Path('/workspace/aktok'))
for seed in study.SEEDS:
    models=root/'models'
    if not (models/f'full_coverage_{seed}.json').exists():study.fit(ds,models,'full','coverage',seed,1800)
    for kind in ('direct','geometry'):
        if not (root/'coverage_readers'/f'{kind}_{seed}.json').is_file():conditioned.fit(ds,root,seed,kind,'coverage')
