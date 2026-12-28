"""Freeze one checkpoint's full native roster independently of other already completed fit seeds."""
from pathlib import Path
import argparse,json,os
import torch
from native import atomic_json
from register import sha


def freeze(root,kind,seed):
    spec=json.loads((root/"protocol.json").read_text());assert kind in spec["variants"]and seed in spec["seeds"]
    tag=f"{kind}_{seed}";p=root/"locks"/(tag+".json");weights=root/"models"/(tag+".pt");receipt=json.loads(weights.with_suffix(".json").read_text())
    w=sha(weights);assert receipt["weights"]==w and receipt["protocol"]==sha(root/"protocol.json")
    for variant in spec["variants"]:
        other=root/"models"/f"{variant}_{seed}.json"
        if other.exists():assert json.loads(other.read_text())["batch_schedule"]==receipt["batch_schedule"]
    if p.exists():
        original=json.loads(p.read_text());assert original["weights"]=={tag:w}and original["protocol"]==sha(root/"protocol.json")
        return
    # Only this exact fit may not already have prospective outcomes when its lock is made.
    assert not list((root/"native").glob("*_"+tag+".npz"))
    inputs=root/"inputs";state=dict(phase=tag,variants=[kind],weights={tag:w},protocol=sha(root/"protocol.json"),code={f:sha(root/"code"/f)for f in ("actor.py","native.py","data.py","vector.py","lock_variant.py")},
        weights_source="One of four prespecified source-validation checkpoints.",sensor="Exterior RGB, known instruction, nominal tick, measured robot pose/fingers, prior actual command. Target predicates accessed only after termination.",
        camera=sha(Path(os.environ["INERTIA_V1C"])),source_recorder=sha(inputs/"native_probe.py"),native_server=sha(inputs/"sim_server.py"),parity=sha(root/"camera_parity.json"),device=torch.cuda.get_device_name(),
        budget="One ordered ACT proposal every ten actually applied native controls, ending at native task success or horizon.",operational_note="Independent per-fit registration. The original variant-wide file-existence guard counted already sealed runs of other fit seeds; exact fit IDs retain the prospective guard and all prior runtime/source hashes.")
    atomic_json(p,state)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("variant");p.add_argument("seed",type=int);a=p.parse_args();freeze(a.root,a.variant,a.seed)
