"""Headline physical outcomes with the corresponding mechanistic controls."""
import json


def takeaways(root, scores):
    def read(name):
        return json.loads((root/name).read_text())

    items = []
    if (root/"actor/contrast/scores.json").is_file() and (root/"encoder_ablation/motor.complete").is_file():
        g=read("actor/contrast/scores.json")["groups"]["familiar"]["arms"]
        m=read("encoder_ablation/motor_scores.json")["groups"]["familiar"]["rates"]
        items.append(("Camera representation","positive",f"With matched ACT architecture and training, original INERTIA completed {g['v1c']['successes']}/180 familiar executions, raw DINO {g['raw']['successes']}/180 and averaged DINO {g['ema']['successes']}/180. In the matched robot-image training experiment the temporal objective gave {m['ordered']['successes']}/180 and the spatial and semantic objective {m['static']['successes']}/180. Robot-image pretraining is the strongest supported difference."))
    if (root/"encoder_ablation/substep/local_map/verified.sha256").is_file():
        m=read("encoder_ablation/substep/local_map/scores.json")["summary"]
        a,b,c=[100*m["object/"+k]["fine"]["0.0005"]["relative_error"] for k in ("dino","ordered","static")]
        items.append(("Motion geometry","positive",f"A local map from physical displacement into visual features predicted a 0.5 mm move in unseen directions with {a:.0f}% relative error for DINO, {b:.0f}% for temporal INERTIA and {c:.0f}% for the spatial training control. All three saw identical renders across eight scenes."))
    if (root/"token_maturity/verified.json").is_file():
        q=read("token_maturity/scores.json")["groups"]["all/all"]
        c=q["contrasts"]["full/mature_prefix"]["goal"];p=q["rates"]
        items.insert(0,("Component breakthrough · temporal attention","positive" if c["task_interval"][0]>0 else "mixed",
                      f"Across {c['n']} matched executions, both policies executed the same first twenty controls. Letting older tokens attend to newer observations already in the window solved {c['a']} tasks. Masking those later observations at each subsequent read solved {c['b']}. Across two panels the change gained 28 solves and lost one."))
    elif (root/"actor/revision/scores.json").is_file():
        items.append(("Temporal attention","mixed","Revising earlier observed tokens changed the first motor command even when all twelve slots contained copies of the same reset observation. The original 33/48 versus 17/48 result includes this startup effect."))
    if (root/"clock_transfer/verified.json").is_file():
        r=read("clock_transfer/transfer_scores.json")["rates"]
        items.append(("Geometric timing on held-out instructions","negative",f"On 180 executions using one frozen motor per fit, geometry completed {r['turn']['solves']}, a direct replan gate {r['direct']['solves']}, fixed timing {r['fixed']['solves']}, and a blind draw from geometry’s duration distribution {r['turn_draw']['solves']}. Only the clocks were held out from these instructions."))
    elif "all · geometric vs direct" in scores["strong"]["contrasts"]:
        z=scores["strong"]["contrasts"]["all · geometric vs direct"]
        items.append(("Geometric timing","mixed",f"Starting from the same strong ACT, geometric timing solved {z['a']}/{z['n']} and the direct gate {z['b']}/{z['n']}."))
    if (root/"encoder_ablation/fixed_cutter/verified.json").is_file():
        d = read("encoder_ablation/fixed_cutter/fresh.json")["scores"]["positive"]["all"]["outcomes"]
        a,b,c = [d["angle/"+k] for k in ("intact","true","exchanged")]
        items.insert(1,("Fixed geometric cutter · learning through the mixer","mixed",f"With the same angle threshold and nearly the same number of retries ({a['calls']} versus {b['calls']}), training the mixer improved complete goals from {a['a']} to {b['a']} of 90 fresh cases. Exchanging reward labels between calibration layouts gave {c['a']}. Much of the gain came from changing which instructions and disturbances received the retry."))
    if (root/"encoder_ablation/recovery_replication/verified.json").is_file():
        d=read("encoder_ablation/recovery_replication/scores.json")["groups"]["all"]["policies"]
        a,b,c=[d[k]["left_goals"] for k in ("turn/adapted/positive","direct/adapted/positive","carry")]
        items.append(("Recovering from a missed lift","mixed",f"Across 90 fresh cases, carrying on solved {c}. Choosing a regrasp from the signed turn solved {a}, and a direct gate solved {b}. Both received the same lift opportunity and recovery motor. Sensor swaps showed that measured finger state carried most of the useful signal for these decisions."))
    elif (root/"encoder_ablation/recovery_credit/verified.json").is_file():
        q=read("encoder_ablation/recovery_credit/scores.json")["rates"]
        a,b=[q["all"][k+"/adapted/positive"] for k in ("turn","direct")]
        s=q["heldout"]["turn/adapted/positive"]
        items.append(("Learning from the consequence of a regrasp","mixed",f"After training on both physical futures of 60 calibration cases, geometry selected branches that solved {a['goals']}/180. Always carrying solved {q['all']['carry']['goals']} and the direct gate solved {b['goals']}. On three instructions withheld from gate training, geometry and always carrying each solved {s['goals']}/{s['n']}. These scores reuse recorded native branches."))
    if (root/"long_geometry/verified.json").is_file():
        q=read("long_geometry/long_scores.json")["groups"]
        items.append(("Long-horizon control","mixed",f"The geometric policy solved {q['exposed']['turn']['solves']}/60 long-task trials with demonstration exposure and {q['withheld']['turn']['solves']}/60 without that instruction. With exposure, direct and fixed timing each solved {q['exposed']['fixed']['solves']}/60. Training distribution materially changes the result."))
    if (root/"encoder_ablation/recovery_surprise/independent_scores.json").is_file():
        u=read("encoder_ablation/recovery_surprise/independent_scores.json");g=u["groups"]["all"];c=g["primary"];r=g["models"]
        items.insert(2,("One shared policy chooses early, late or continue","mixed",f"Full-trajectory task credit trained the mixer at both observations. Geometry solved {c['a']}/90, the matched direct gate {c['b']}/90, and always retrying early {r['always_early_retry']['goals']}/90. The three-future oracle could solve {g['oracle']}/90. The full cohort includes 36 new late disturbances and 54 previously measured placement cases."))
    if (root/"short_holdout/policy_release.json").is_file():
        d=read("short_holdout/seed_panel_2/scores.json")["rates"]
        familiar=d["all/familiar/all/turn_dynamic"];held=d["all/unseen/all/turn_dynamic"]
        items.insert(3,("When the motor also has to transfer","negative",f"Geometry completed {familiar['success']}/{familiar['n']} on instructions included in motor training and {held['success']}/{held['n']} when those same instructions were withheld, on the same physical starts. Held lifts fell from {familiar['lift']} to {held['lift']} of {held['eligible']} eligible cases. On one start the robot was instructed to pick up tomato sauce and lifted the milk."))
    return items

