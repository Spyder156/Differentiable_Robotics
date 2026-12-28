"""Re-use the fresh-reset native runner for the paired previous-command correction."""
import sys
from pathlib import Path
import json
import repr_native as base
from corrected_runtime import CorrectedMotor
root=base.STUDY
base.OUT=Path('/dev/shm/dec27_outcome/repr_corrected')
base.MODES=[actor+'__'+tag for tag in ['no_previous','own_previous'] for actor in ['raw_pooled_128','raw_transfer_128','inertia_transfer_128']]+['anchor']
base.CASES=[(s,t,n) for n in [18,36] for t in [0,4] for s in ['spatial','object','goal','10']]
# Keep the two studies isolated while using exactly the same paired physical engine.
class Paths:
    def __truediv__(self,f):
        if f=='models':return Weights()
        return root/f
class Weights:
    def __truediv__(self,f):
        actor,rest=f.split('__',1)
        tag=rest.removesuffix('_11.pt')
        return root/'correction'/tag/(actor+'_11.pt')
base.STUDY=Paths()
base.ReprMotor=CorrectedMotor
base.OUT.mkdir(exist_ok=True)
(base.OUT/'correction_runtime.json').write_text(json.dumps({p.name:base.digest(p.read_bytes()) for p in [root/'corrected_runtime.py',Path(__file__)]}))
base.main()
