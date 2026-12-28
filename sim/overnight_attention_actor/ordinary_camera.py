"""Prespecified equal-supervision camera comparator, reusing the unmodified main ACT continuation."""
from pathlib import Path
import argparse, json
import compact
from native import atomic_json
from register import sha


def setup(root,weights):
    sub=root/"ordinary_camera";study=sub/"camera_study";study.mkdir(parents=True,exist_ok=True)
    for folder in ("assets","native","locks","models"):(study/folder).mkdir(exist_ok=True)
    for name in ("code","inputs","models","data","logs","protocol.json"):
        p=sub/name
        if not p.exists():p.symlink_to(root/name,target_is_directory=(root/name).is_dir())
    parent=root/"camera_study"
    for name in ("projections.npz","motion.py"):
        out=study/"assets"/name
        if not out.exists():out.symlink_to(parent/"assets"/name)
    if not (study/"assets/selected.pt").exists():(study/"assets/selected.pt").symlink_to(weights.resolve())
    for s in (11,22,33):
        for ext in ("pt","json"):
            out=study/"models"/f"original_cells_{s}.{ext}"
            if not out.is_symlink():out.symlink_to(parent/"models"/out.name)
    spec=json.loads((parent/"protocol.json").read_text())
    spec.update(method="Ordinary causal attention trained on the same 24 visual source instructions, input streams, time/control support, and physical supervision as displacement. The internal 'learned_cells' tag in this separate root denotes attention_physical. Reuse same matched frozen and original-cell episodes only after fingerprint and timing checks.",trained_camera=sha(weights),runner=sha(Path(__file__)),source_reference=sha(parent/"protocol.json"))
    out=study/"protocol.json"
    if out.exists():assert json.loads(out.read_text())==spec
    else:atomic_json(out,spec)
    return sub,spec


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("command",choices=("register","fit"));p.add_argument("root",type=Path);p.add_argument("weights",type=Path);p.add_argument("--seed",type=int);a=p.parse_args()
    sub,spec=setup(a.root,a.weights)
    if a.command=="fit":
        compact.settings=lambda root:spec
        bank=compact.RegionalBank(sub,("train","validation"));compact.prepare(sub,bank,"learned_cells");compact.fit(sub,bank,"learned_cells",a.seed)
