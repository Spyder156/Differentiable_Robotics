from pathlib import Path
import hashlib,json,sys
from joint import METHODS,SEEDS,CANDIDATES

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        while chunk:=f.read(1<<20):h.update(chunk)
    return h.hexdigest()
def protocol(root):
    cases=[dict(suite=s,task=i,init=j) for s in ('spatial','object','goal','10') for i in range(10) for j in (18,36)]
    spec=dict(cases=cases,methods=METHODS,seeds=SEEDS,candidates=CANDIDATES,steps=6000,batch=20,
        validation=[1500,3000,4500,6000],primary='Native whole-task success of turn vs direct and fixed. Aggregate the three seeds inside task before cluster bootstrap. Report all forty task identities and the ten unseen tasks separately.',
        design='Two ordered motor plans per completed 12-control block for every method. The first always starts at 0. The second is chosen online at 2,4,6,8 or 10. Every training sample marginalizes the cost of each admissible segmentation over all twelve demonstrated seven-coordinate actions. The turn is measured in all 2304 coordinates of the goal-conditioned enriched observation. All motors read those same coordinates. No cross-episode alignment loss. No future observation reaches the predictor at a simulated decision time.',
        methods_detail='Fixed6, learned direct gate, monotone geometric turn, turn with action-conditioned 1/4-control finite displacement prediction, and a gradient-isolated turn head. The latter still learns its representation from motor error. Training sums losses of real alternative ordered sequences, never interpolates mutually exclusive controls. Deterministic actor uses ACT ordered decoder with zero latent in training and deployment.',
        controls='All modes use the same architecture, initialization and source episode minibatch schedule per seed. Source-only scaling. Native learned hazards sample from shared fixed uniform noise indexed by task/start/block/phase independently of the policy trajectory. Geometry additionally runs against source-calibrated random durations in the same trained actor to isolate boundary placement. Every schedule has two calls per full block. Report last partial blocks and realized call count.',
        resources='Original 1183 train episodes; 131 validation episodes. No unseen episode is used to fit or select models. Frozen original INERTIA v1c image encoder. Actual physical truth from simulator is for post-episode scoring only.')
    file=root/'protocol.json'
    if file.exists():assert json.loads(file.read_text())==json.loads(json.dumps(spec))
    else:file.write_text(json.dumps(spec,indent=2)+'\n')
if __name__=='__main__':protocol(Path(sys.argv[1]))
