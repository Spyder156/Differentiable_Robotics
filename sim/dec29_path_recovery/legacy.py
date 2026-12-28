"""Extract the immutable historical 2-D module from the earlier checked-in study."""
import argparse,ast,json,shutil
from pathlib import Path
from protocol import sha,write

def stage(hdd):
    here=Path(__file__).resolve().parent;out=hdd/'dec29_path_recovery'/'historical_2d';out.mkdir(exist_ok=True)
    source=here.parent/'dec28_recovery/gate.py';original=source.read_text();tree=ast.parse(original)
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Gate')
    code=ast.get_source_segment(original,cls)
    (out/'legacy_gate.py').write_text('import torch\nfrom torch import nn\nfrom torch.nn import functional as F\n'+code+'\n')
    parent=hdd/'dec28_recovery/gates';lock=json.loads((parent/'gate_lock.json').read_text());weights={}
    for seed in (11,22,33):
        name=f'inertia_signed_{seed}.pt';assert sha(parent/name)==lock['weights'][name]
        shutil.copy2(parent/name,out/name);weights[name]=sha(out/name)
    write(out/'source.json',dict(original_module=sha(source),class_source=sha(out/'legacy_gate.py'),weights=weights,
        role='Historical transfer-only comparator: actual frozen 48-dimensional two-mug endpoint-payoff model and original signed 2D projection, scored independently on each 16-frame downsampled window with its white goal bit, but thresholds calibrated on the same unlabeled validation histories. Different actor/pretraining origin. Newly fitted signed2 is the fair historical-operator reimplementation. Neither supplies targets to the new policy.'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('hdd',type=Path);stage(p.parse_args().hdd)

