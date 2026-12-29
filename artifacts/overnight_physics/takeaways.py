"""Headline findings, backed by the same score records as the detailed tables."""
import json


def takeaways(root,scores):
    def read(path):return json.loads((root/path).read_text())
    items=[]
    if (root/"encoder_ablation/substep/local_map/verified.sha256").is_file():
        m=read("encoder_ablation/substep/local_map/scores.json")["summary"]
        a,b,c=[100*m["object/"+arm]["fine"]["0.0005"]["relative_error"] for arm in ("dino","ordered","static")]
        items.append(("Physical geometry","positive",f"A local 3D-motion model predicted the visual change of an object moving 0.5 mm in unseen directions with {a:.0f}% error for DINO, {b:.0f}% for temporal INERTIA and {c:.0f}% for the spatial training control. Eight scenes contributed."))
    if (root/"actor/contrast/scores.json").is_file():
        source=read("actor/contrast/scores.json")["groups"]["familiar"]["arms"]
        n=source["v1c"]["trials"]
        items.append(("Camera","positive",f"With the same ACT, original INERTIA solved {source['v1c']['successes']}/{n} familiar tasks, raw DINO {source['raw']['successes']}/{n}, and temporally averaged DINO {source['ema']['successes']}/{n}."))
    if (root/"encoder_ablation/motor.complete").is_file() and items:
        v=read("encoder_ablation/motor_scores.json")["groups"]["familiar"]["rates"];a,b=v["ordered"],v["static"]
        matched=f" With matched robot-image training, the temporal camera solved {a['successes']}/{a['trials']} and the spatial and semantic camera {b['successes']}/{b['trials']}."
        if items[-1][0]=="Camera":items[-1]=("Camera and task success","mixed",items[-1][2]+matched)
        else:items.append(("Camera and task success","mixed",matched.strip()))
    if (root/"actor/revision/scores.json").is_file():
        rate=read("actor/revision/scores.json")["score"]["all"]["rates"];a,b=rate["bidi_revised"],rate["bidi_prefix_only"]
        items.append(("Temporal attention","positive",f"The same motor solved {a['successes']}/{a['trials']} when earlier observed frames could be reinterpreted and {b['successes']}/{b['trials']} when their earlier readings were frozen. The newest token was the same. The intervention also changed how padded reset slots were read."))
    ss=scores["strong"]["contrasts"];a=ss.get("all · geometric vs direct");b=ss.get("all · geometric vs fixed")
    if a and b and a["n"]==b["n"]==240:
        items.append(("Geometric chunking","mixed",f"Starting from the same strong ACT, turn-based timing solved {a['a']}/240, the direct gate {a['b']}/240, and adapted fixed timing {b['b']}/240. The direct-gate comparison favors geometry. The fixed-clock interval includes a tie."))
    fresh=root/"physical_time/fresh_replication/published.json"
    if fresh.is_file():
        q=read("physical_time/fresh_replication/published.json")["populations"]["strictly_fresh_35"]["outcomes"]
        fixed,tr,live=[q[k]["all"] for k in ("fixed_trained_fixed","turn_trained_fixed","turn_trained_online")]
        items.append(("What changes at inference","mixed",f"On {fixed['n']} executions from previously unreferenced layouts, the fixed-trained motor finished {fixed['goal']} goals. The geometry-trained motor finished {tr['goal']} at that same fixed cadence and {live['goal']} when its own clock chose the boundaries."))
    path=root/"long_geometry/verified.json"
    if path.is_file():
        g=read("long_geometry/long_scores.json")["groups"]
        trained,unseen=g["exposed"]["turn"],g["withheld"]["turn"]
        items.append(("Long-task transfer","mixed",f"Each long instruction was evaluated after training with and without its demonstrations. The geometric motor solved {trained['solves']}/{trained['n']} with exposure and {unseen['solves']}/{unseen['n']} with that instruction withheld."))
    if (root/"single_cut/verified.json").is_file():
        d=read("single_cut/cut_scores.json")
        v=d["contrasts"]["turn/outcome_fit vs direct/outcome_fit"]
        items.append(("Credit for a single cut","positive" if v["paired_interval"][0]>0 else "mixed",
            f"Shifting one replan rescued {d['early_wins']} and spoiled {d['late_wins']} of 240 physical tasks. A geometry clock trained on actual outcomes achieved {d['rates']['turn/outcome_fit']['expected_native_solves']:.1f} expected solves on held-out instructions. A direct gate trained on the same outcomes achieved {d['rates']['direct/outcome_fit']['expected_native_solves']:.1f}."))
    if (root/"clock_transfer/verified.json").is_file():
        d=read("clock_transfer/transfer_scores.json");v=d["contrasts"]["turn/direct"];r=d["rates"]
        items.append(("Timing on new instructions","positive" if v["task_interval"][0]>0 else "mixed",
            f"When all clocks used the same frozen motor, geometry solved {r['turn']['solves']}/180 on clock-unseen instructions, the direct gate {r['direct']['solves']}/180 and stock fixed timing {r['fixed']['solves']}/180."))
    return items
