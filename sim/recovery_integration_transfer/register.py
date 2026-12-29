"""Seal transfer between two distinct motors with the same observed chunk support."""
import hashlib
import json
import sys
from pathlib import Path

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main(root):
    folder=root/"transfer";folder.mkdir(exist_ok=True)
    paths=[root/"native/protocol.json",root/"foundation/protocol.json",root/"foundation_source/protocol.json",root/"model/gates/gate.py"]
    spec=dict(parent={str(p.relative_to(root)):sha(p) for p in paths},goals=["carry","early_retry","late_retry"],
      design="Two distinct frozen base motors, ACT and released pi0.5. Both have the same task-reference correction motor. Compare whether the timing readout trained on one motor transfers to the other and whether signed full-dimensional turns transfer better than a direct head. One frozen INERTIA camera and causal ACT mixer observes both policies' real exterior frames, proprioception, applied controls and instruction. Both gates see exactly the remaining committed subqueue of each motor's ten-step plan. Everything after the commitment ends is masked for BOTH policies before source training and evaluation.",
      source="Per motor 60 source starts across six tasks on layouts 28 and 31; same three measured terminal returns, three seeds, 300 updates per head, zero utility threshold. Fit normalization and learn weights separately in each source domain. Keep both fixed on transfer.",
      target="ACT and pi0.5 each face the same 90 starts. Within each target domain compare ACT-trained and pi-trained geometric and direct selectors; test against ordinary execution and both own-source and transferred simple finger/wrist readouts. Freeze all four decisions on each domain before opening new pi outcomes. ACT main labels can independently be released on their originally registered timetable. No new test configurations tuned on those labels.",
      scope="Both motors have the same early/late affordance and use the same privileged source trajectory if chosen. The observer and action history are shared across domains; each motor retains its own base competence, opportunities and data distribution. Compare cross-task as well as cross-motor transport; only three held-out instructions and two layouts.",
      audit="Re-render exact released-policy actions only through each causal opportunity, check robot state and external 256px checksum on every requested tick against its native capture. Feed original unmodified encoder to those pictures on the original project worker. Withheld goals, object poses and contact truth never enter timing features.")
    path=folder/"protocol.json"
    if path.exists():assert json.loads(path.read_text())==spec
    else:path.write_text(json.dumps(spec,indent=2)+"\n")
    print(sha(path))

if __name__=="__main__":main(Path(sys.argv[1]))
