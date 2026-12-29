"""Seal independent actuator teaching, clock calibration and paired physical deployment."""
import argparse
import hashlib
import json
from pathlib import Path
from design import MODES,key

def register(root):
    original=json.loads((root/"protocol.json").read_text())
    block=set(original["excluded"]+original["layouts"]["source"]+original["layouts"]["test"])
    select=sorted(set(range(50))-block,key=lambda i:key(f"frozen-option-payoff-calibration/{i}"))[:2]
    rows=[];template={r["task_name"]:r for r in original["rows"]if r["split"]=="source"}
    for layout in select:
        for mode in MODES:
            for task,src in sorted(template.items()):
                rows.append(dict(src,id=f"{task}_i{layout:02}_{mode}",split="calibration",init=layout,mode=mode,
                                seed=int(key(f"native-recovery-seed/{task}/{layout}")[:8],16)))
    spec=dict(primary_protocol=hashlib.sha256((root/"protocol.json").read_bytes()).hexdigest(),calibration=rows,
         calibration_layouts=select,target=[r["id"]for r in original["rows"]if r["split"]=="test"],
         actor="Original frozen bidi11 memory and ACT decoder; learned option conditions the action queries, intention token and output residual; option zero returns the exact original plan.",
         teacher="Only physically successful, exercised source recovery branches at source layouts 31 and 28; source demonstration has target mask/geometry/phase, student has none. Loss on ordered actions, applied jaw, and future measured end-effector displacement.",
         event="At early or late supplied same opportunities. If invoked, the correction option remains active through terminal goal or fixed horizon, emitting a fresh ACT plan each ordinary ten-tick query. At onset issue one current-observation proposal. Causal age is ticks since the policy's own switch.",
         optimizer="Fixed seed 11, 2600 AdamW updates, minibatch 48, balanced by successful physical branch; 1/3 onset, 1/3 entire suffix, 1/3 observed change neighborhoods. No target-based model selection.",
         clocks="Fit signed turn/direct/age return heads with identical signed-vs-direct source schedules on 60 new actual carrying/option-early/option-late native triplets. Actuator was never fitted on these clock-calibration layouts.",
         native_primary=["carry","early_active","late_active","signed","direct"],
         neutral="Same-weight exact zero-token computation. Primary original carry and early/late refresh controls; independently replicate frozen zero-token on source, and checked intervention histories.",
         test_comparison="90 registered test starts, 6 source-supported vs 3 additional task identities, known hard long benchmark. Report paired whole-goal, true grasp/25-mm lift, calls and eligible opportunities.")
    out=root/"intent/protocol.json";out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():assert json.loads(out.read_text())==spec
    else:out.write_text(json.dumps(spec,indent=2)+"\n")
    print(select,len(rows),hashlib.sha256(out.read_bytes()).hexdigest())
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);register(p.parse_args().root)
