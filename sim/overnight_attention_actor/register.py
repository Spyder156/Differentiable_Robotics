"""Freeze the source, native cohorts, principal contrasts and compute before observing results."""
from pathlib import Path
import hashlib,json,sys

VARIANTS={
 "gru":("gru","none"),"causal":("causal","none"),"bidi":("bidi","none"),
 "goal_memory":("memory","none"),"correspond":("correspond","none"),"binding":("binding","none"),
 "binding_state":("binding","state"),"binding_action":("binding","action")}
SEEDS=(11,22,33)

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def register(root):
    code=root/"code";dest=root/"protocol.json"
    # Balance duration and suite identities; all methods share these exact physical start IDs.
    cases=[dict(suite=s,task=i,init=j,exposure="unseen" if s=="10" else "familiar")for s in ("spatial","object","goal","10")for i in range(10)for j in (14,32)]
    d=dict(variants=VARIANTS,seeds=SEEDS,cases=cases,batch=80,steps=18000,validate=[4500,9000,13500,18000],history=12,horizon=20,execute=10,
           code={f:sha(code/f)for f in ("actor.py","data.py","fit.py","register.py")},
           hypotheses="Primary: causal strictly triangular self-attention versus bidirectional self-attention restricted to exactly the same 12 observed frames, before fixed-ten motor decisions. Replicate across fit seeds. Pair both with a nearly parameter-matched GRU. Secondary: goal-conditioned temporal spatial memory vs ordinary bidirectional mixing, patch correspondence, causal versus observed-window binding, state-only vs action-conditioned future visual prediction.",
           objective="Shared frozen full 2304-D INERTIA encoder. Predict 20 ordered normalized native commands using an ACT conditional latent prior plus .12 future-proprioception loss and .025 KL. Same sampled time indices, source normalization and optimizer/checkpoint selection for every kind and source fit seed. Auxiliary prediction uses only future observations as training labels, after encoding current history. At deployment only the current history, instruction embedding, measured 8-D pose/fingers, elapsed observation tick and actual previous 7-D motor command are exposed.",
           acquisition="Count named movable BDDL subjects, true fingerpad contact/grasp, simultaneous 25-mm held target lift, final native goal, drawer-only and other fixtures separately. Geometry data retrieved post hoc; no hidden goal state or future image enters policy. Native cameras range across all 40 task indices. All 10 tasks in the '10' suite are excluded from demonstrations used for fitting.",
           scores="Native final task success, task-cluster paired bootstrap, wins/losses/ties per seed and separate suite/exposure. Report each flat and geometry-target stage, failed attempts, exact start image/state fingerprints, observed prefixes before divergence, cut cadence and action count. One physical trajectory per actor/start for 8×3×80. Case ordering and decisions fixed before testing. Supplementary scheduler research registered separately. Time is the nominal control-tick index, not an externally measured asynchronous timestamp.")
    if dest.exists():assert json.loads(dest.read_text())==json.loads(json.dumps(d))
    else:dest.write_text(json.dumps(d,indent=2)+"\n")
if __name__=="__main__":register(Path(sys.argv[1]))
