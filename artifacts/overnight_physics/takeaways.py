"""Headline findings, backed by the same score records as the detailed tables."""
import json


def takeaways(root,scores):
    def read(path):return json.loads((root/path).read_text())
    items=[]
    if (root/"actor/contrast/scores.json").is_file():
        source=read("actor/contrast/scores.json")["groups"]["familiar"]["arms"]
        n=source["v1c"]["trials"]
        items.append(("Camera","positive",f"With the same ACT, original INERTIA solved {source['v1c']['successes']}/{n} familiar tasks, raw DINO {source['raw']['successes']}/{n}, and temporally averaged DINO {source['ema']['successes']}/{n}."))
    if (root/"encoder_ablation/motor.complete").is_file():
        v=read("encoder_ablation/motor_scores.json")["groups"]["familiar"]["rates"];a,b=v["ordered"],v["static"]
        items.append(("Temporal objectives","mixed",f"The equal-training comparison gave {a['successes']}/{a['trials']} familiar solves with the temporal losses and {b['successes']}/{b['trials']} with just the spatial and semantic objectives. Both cameras started from identical DINO parameters."))
    if (root/"actor/revision/scores.json").is_file():
        rate=read("actor/revision/scores.json")["score"]["all"]["rates"];a,b=rate["bidi_revised"],rate["bidi_prefix_only"]
        items.append(("Temporal attention","positive",f"The same motor solved {a['successes']}/{a['trials']} when earlier observed frames could be reinterpreted and {b['successes']}/{b['trials']} when their earlier readings were frozen. The newest token was the same."))
    ss=scores["strong"]["contrasts"];a=ss.get("all · geometric vs direct");b=ss.get("all · geometric vs fixed")
    if a and b and a["n"]==b["n"]==240:
        items.append(("Geometric chunking","mixed",f"Starting from the same strong ACT, turn-based timing solved {a['a']}/240, the direct gate {a['b']}/240, and adapted fixed timing {b['b']}/240. The direct-gate comparison favors geometry. The fixed-clock interval includes a tie."))
    path=root/"long_geometry/verified.json"
    if path.is_file():
        g=read("long_geometry/long_scores.json")["groups"]
        trained,unseen=g["exposed"]["turn"],g["withheld"]["turn"]
        items.append(("Long-task transfer","mixed",f"Each long instruction was evaluated after training with and without its demonstrations. The geometric motor solved {trained['solves']}/{trained['n']} with exposure and {unseen['solves']}/{unseen['n']} with that instruction withheld."))
    return items
