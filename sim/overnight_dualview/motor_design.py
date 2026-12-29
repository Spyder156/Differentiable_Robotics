"""Freeze the synchronized dual-view experiment before native trajectories."""
import hashlib
import json
import os
from pathlib import Path

ARMS = ("ordered","static")
VIEWS = ("repeat","dual")
SEEDS = (11,22,33)
SCRIPTS = ("motor_design.py","motor_fit.py","native_dual.py","score_dual.py")
RUNTIME = ("actor.py","data.py","fit.py","native.py","register.py","vector.py","measure.py","prefixes.py")


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(2**20), b""): h.update(chunk)
    return h.hexdigest()


def write(path, value, sealed=False):
    path=Path(path)
    if path.exists() and sealed:
        assert json.loads(path.read_text())==value, path
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f".{os.getpid()}.part")
    tmp.write_text(json.dumps(value,indent=2)+"\n")
    tmp.replace(path)


def protocol(root):
    path=root/"motor_protocol.json"
    runs=[dict(suite=s,task=t,init=i,exposure="unseen" if s=="10" else "familiar")
          for s in ("spatial","object","goal","10") for t in range(10) for i in (14,31)]
    scripts=Path(__file__).parent
    runtime=root/"actor_runtime"
    if not runtime.is_dir():runtime=root/"code/actor_runtime"
    parent=root/"source/motor_protocol.json"
    assert json.loads(parent.read_text())["cases"]==runs
    now=dict(arms=list(ARMS),views=list(VIEWS),seeds=list(SEEDS),cases=runs,steps=18000,
             batch=80,checkpoints=[4500,9000,13500,18000],history=12,horizon=20,cadence=10,
             programs={f:sha(scripts/f)for f in SCRIPTS},runtime={f:sha(runtime/f)for f in RUNTIME},
             inputs="Every region receives exterior32 and wrist32 for dual, or exterior32 twice for repeat. The global cell is the first of the 17 regions. All visual, proprioceptive and previous-command inputs are contemporaneous or past. The camera and live kernel evaluate both real views in each condition, then replace the wrist channels only in the repeat condition.",
             sampling="One original source split, train-only feature scaling, same random model initialization and all 18,000 exact demonstration minibatches for both views and both camera arms, matched objective and source-only checkpoint selection, the same 20-step ACT posterior in training and its zero latent in deployment. One fixed call every ten controls.",
             endpoint="Primary intervention is dual minus repeated exterior within each fixed camera. Score native whole task on familiar and withheld long groups separately, named-object bilateral grasp and >=25mm held lift, all four initial fingerprints including wrist RGB, and both camera histories through the first different applied control. Results condition on one fitted encoder per objective; the within-camera contrast pairs on exactly one physical worker. Interaction across camera objectives also changes worker.",
             prior="All current camera/ACT/source settings selected before this execution. These same native start IDs have historical results under other sensors and motors. This is a registered prospective policy comparison with reused benchmark initializations.")
    now["design"]=sha(root/"source/design.json")
    now["parent_roster"]=sha(parent)
    if not path.exists():
        assert not list((root/"outputs").glob("*/native/*.npz"))
    write(path,now,True)
    return now
