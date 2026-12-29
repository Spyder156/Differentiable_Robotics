"""Compare the original unsigned curvature cut to directional and direct readouts."""
import hashlib
import json
import sys
from pathlib import Path

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main(root):
    dest=root/"curvature";dest.mkdir(exist_ok=True)
    parents=[root/"transfer/protocol.json",root/"native/intent/protocol.json",root/"model/gates/gate.py"]
    spec=dict(parents={str(p.relative_to(root)):sha(p) for p in parents},
      motivation="The existing signed gate computes a 192-dimensional turn but reads its projection onto a single source reference direction. That tests a narrower mechanism than the original proposal that bends in any direction can license a new chunk.",
      models={"energy":"Fixed isotropic curvature ||unit(h8-h4)-unit(h4-h0)||_2 on the learned full-dimensional causal surface. Standardize using source-only median and dispersion. All 192 axes contribute, no learned boundary head or direction selection.",
              "context_turn":"A task- and committed-plan-conditioned query reads every signed turn coordinate and every squared turn coordinate. Shared clock mixer, common normalized readout, no labels for task phases or cross-episode alignment.",
              "context_direct":"Identical learned parameters as context_turn, same mixer and external inputs. Apply the same linear-plus-quadratic query to the normalized current mixed state instead of its change in tangent."},
      fits="Three seeds 11,22,33, 300 AdamW updates on measured early/late/carry terminal returns per head and source domain. Common camera, frozen 192D ACT mixer, nine causal enriched states, only remaining committed ten commands. Every normalization fitted only to its source data. Use mean three-seed policy score and threshold zero.",
      domains="ACT/reference and pi0.5/reference train on their own 60 native starts; transfer both ways on 90 per acting domain. Original ACT/reference outcomes known when registered so exploratory. Fresh pi0.5 outcomes unopened. Separately calibrate the learned ACT retry's entry on 60 source starts (layouts 22/46) and seal choices for the 90 new-layout starts before accessing that option's aggregate terminal outcomes.",
      comparison="Report all three heads, fixed carry, source-best constant, signed/global-axis and original direct wherever available; all 90 outcomes, task strata, paired rescues and regressions. Strongest test of the original hypothesis: fixed energy or context-turn improves over its direct comparator with a physically useful recovery motor and transfers to held-out tasks. Small samples and multiple exploratory heads limit claims.")
    p=dest/"protocol.json"
    if p.exists():assert json.loads(p.read_text())==spec
    else:p.write_text(json.dumps(spec,indent=2)+"\n")
    print(sha(p))
if __name__=="__main__":main(Path(sys.argv[1]))
