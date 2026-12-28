"""Declare the fresh native test roster before receiving the held-out policy predictions."""
import hashlib,json,sys
from pathlib import Path
h=Path(sys.argv[1]);base=h/"dec29_path_actor/transfer";out=h/"continuity_grip";out.mkdir(exist_ok=True)
old=json.loads((base/"protocol.json").read_text())
cases=[dict(suite=r["suite"],task=r["task"],instruction=r["instruction"],init=27,group=("familiar" if r["family"] in ("seen","omitted") else r["family"])) for r in old["cohort"] if (r["suite"],r["task"])!=("goal",0)]
assert len(cases)==17 and sum(x["group"]=="familiar" for x in cases)==5
proto=dict(cohort=cases,variants=["parent","bce","event"],fit_seed=11,
    prior_sha256=hashlib.sha256((h/"dec29_path_actor/inputs/predictive_11.pt").read_bytes()).hexdigest(),
    design="Same unmodified frozen predictive ACT, 6-step sensor history, fixed plan queries every ten controls. Same nominal 6D arm plan. Event or BCE head overrides only the binary gripper sign. Feed actual applied gripper to the next sensor. Preserve full native words, camera, proprioception and eight-state native task limits. New 17 task-starts include one initialization per task. No target ground truth or simulator phase reaches the policy. One controller fit per policy variant; native outcomes do not select parameters.",
    endpoints="Report official goal, new placement predicate, true intended-object contact, bilateral target grasp, target-held 25 mm lift, secondary first sustained 3-tick grasp, distractor acquisition, gripper switch counts, exact shared prefix/link before first different applied command. Separate five familiar single-goal picks from the 12 withheld task identities. Bootstrap at instruction level only if reported (small counts).",
    known_prior="Selection of the task roster follows a previously examined 18-instruction transfer panel. Initialization 27 is excluded from that prior panel. The same 17 words are used for all arms; this is prospective native deployment on new starting states, not a new unseen-instruction roster.")
(out/"protocol.json").write_text(json.dumps(proto,indent=2)+"\n")
