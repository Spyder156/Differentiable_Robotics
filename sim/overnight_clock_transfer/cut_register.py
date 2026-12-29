"""Lock the controlled single-replan intervention before observing its consequences."""
import json
import sys
from pathlib import Path
from transfer_design import atomic, sha


def register(root):
    parent = json.loads((root/"inputs/transfer_protocol.json").read_text())
    starts = [5,8,15,18,23,28,36,43]
    cases = []
    for idx, task in parent["tasks"].items():
        for j, init in enumerate(starts):
            cases.append(dict(suite=task["suite"],task=task["task"],task_index=int(idx),init=init,
                              fold=task["fold"],validation=j in (1,5),block=20*((task["task"]+j)%4)))
    assert len(cases)==240
    d = dict(cases=cases, motor=sha(root/"inputs/bidi_11.pt"), camera=sha(root/"inputs/camera.pt"),
             source_clock_protocol=sha(root/"inputs/transfer_protocol.json"),
             source_clocks={p.name:sha(p) for p in sorted((root/"initial").glob("*"))},
             code={p.name:sha(p) for p in sorted((root/"code").glob("cut_*.py"))},
             interventions="Two independent resets per physical start. Frozen 18k ACT seed 11 serves every command. In one designated 20-action block shift its second launch from phase 10 to phase 6, then resume the identical fixed-ten rule at the next block. Both arms continue to the native goal or standard horizon. The checkpoint, histories, proposals and applied commands must match until the first changed launch.",
             evaluation="Primary comparison is mean exact terminal success under the outcome-fitted geometric and direct hazards on tasks withheld from that clock. Each pair supplies both potential native outcomes. Also score their deterministic policies, unadapted clocks, always early, always late, and the ideal choice after knowing both outcomes. Source and target roles swap across two task-disjoint folds. An episode that ends before the decision has the observed common terminal outcome under either choice.",
             fitting="For each half of 15 tasks initialize from its source-only imitation clock on the same frozen ACT. Source-only train/validation starts 6/2 per task. Update all clock parameters using native binary goal differences and KL regularization to source imitation. Prespecified updates 0,40,120,240, select by exact expected source-validation goal success, break ties at earlier update. Three optimization seeds, one shared physical motor. No object or human-annotated events as policy input.")
    assert parent["motor_weights"]["11"] == d["motor"]
    if (root/"protocol.json").exists():
        assert json.loads((root/"protocol.json").read_text())==d
    else:
        atomic(root/"protocol.json",d)
    return d


if __name__=="__main__":
    register(Path(sys.argv[1]))
