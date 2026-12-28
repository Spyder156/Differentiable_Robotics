"""Quantify the one-step teacher-command baseline under the original ±2-tick demo metric."""
import argparse,json,sys
from pathlib import Path
import numpy as np

def measure(root):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"sim/continuity_grip"))
    from fit import calibrate
    with np.load(root/"val.npz") as f:data={k:f[k] for k in f.files}
    prior=(data["x"][:,192+8+6]>0)
    # Echoing the actual prior history gives a one-tick delay. A closed-loop echo
    # policy that opens on reset has no way to initiate its first close.
    value={"previous_expert_command_as_current_on_fixed_history":calibrate(np.stack([prior,~prior],axis=1),data),
           "self_previous_prediction_from_reset":calibrate(np.zeros((len(prior),2)),data),
           "episodes":len(data["task"]),"controls":len(prior)}
    (root/"teacher_echo.json").write_text(json.dumps(value,indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);measure(p.parse_args().root)
