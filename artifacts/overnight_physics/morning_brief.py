"""Produce a one-page internal handoff with links into the full native study."""
import html
import json
import sys
from pathlib import Path


def build(root):
    def load(path):return json.loads((root/path).read_text())
    def esc(text):return html.escape(str(text))
    def row(label,readout,conclusion):return f"<tr><th>{esc(label)}</th><td>{esc(readout)}</td><td>{esc(conclusion)}</td></tr>"

    marker=root/"short_holdout/policy_release.json"
    if not marker.is_file():return
    motor=load("short_holdout/seed_panel_2/scores.json")
    mem=load("token_maturity/scores.json")["groups"]["all/all"]["contrasts"]["full/mature_prefix"]["goal"]
    clocks=load("clock_transfer/transfer_scores.json")["rates"]
    cutter=load("encoder_ablation/fixed_cutter/fresh.json")["scores"]["positive"]["all"]["outcomes"]
    retry=load("encoder_ablation/recovery_replication/scores.json")["groups"]["all"]["policies"]
    cold=motor["rates"]
    rows=[]
    rows.append(row("Camera initialization","Original INERTIA 160/180 · raw DINO 134/180 · averaged DINO 113/180.",
        "A robot-trained camera helped on familiar tasks. With equal robot-image training, the temporal objective scored 153/180 and the spatial and semantic control 160/180."))
    rows.append(row("Historical attention",f"Whole goals {mem['a']}/{mem['n']} with older tokens allowed to use new evidence, {mem['b']}/{mem['n']} with that access masked.",
        f"Both policies executed the same first 20 actions. Over two instruction panels there were {mem['wins']} gains and {mem['losses']} loss. A separately trained causal motor remains competitive."))
    get=lambda k:cutter["angle/"+k]["a"]
    rows.append(row("Train the mixer; freeze the cutter",f"Fresh recovery layouts: {get('intact')} → {get('true')}/90 after reward training. Exchanging the reward labels across calibrated layouts gave {get('exchanged')}/90.",
        "An unchanged boundary rule can become useful through its representation. The control credited most of the improvement to coarser instruction and disturbance regularities."))
    rows.append(row("Geometric timing on new instructions",f"Geometry {clocks['turn']['solves']}, direct gate {clocks['direct']['solves']}, fixed {clocks['fixed']['solves']}, blind durations {clocks['turn_draw']['solves']}. Each ran 180 times.",
        "Only the timing policy was held out from the instruction. Native goals give no transfer advantage to the live geometric cut in this matched test."))
    rows.append(row("Both motor and timing held out",
        "Across 60 unseen executions: "+", ".join(name+" "+str(cold["all/unseen/all/"+arm]["success"]) for arm,name in (("turn_dynamic","geometry"),("direct_dynamic","direct"),("fixed_fixed","fixed")))+".",
        f"With its task included in motor training, the same geometric architecture solved {cold['all/familiar/all/turn_dynamic']['success']}/60 on the same layouts. In one recorded failure the robot lifts milk when instructed to place tomato sauce."))
    rows.append(row("Reward-trained signed recovery",f"Across 90 fresh cases: geometry {retry['turn/adapted/positive']['left_goals']}, direct {retry['direct/adapted/positive']['left_goals']}, always carry {retry['carry']['left_goals']}.",
        "Both physical futures were measured and decisions were sealed before the new outcomes. The decision opportunity and the retry motion were supplied."))
    for slug,title,explain in (
        ("recovery_third","Independent dual-view geometric test","A finger-only head solved 22/45. At two retries per instruction, signed geometry solved 12/45 and direct 17/45. Each method received the same supplied opportunity and recovery motor."),
        ("recovery_early","Can vision matter before contact?","Always retrying reached the two-branch oracle of 35/54. At exactly 18 retries, both sensor readouts solved 28/54. These cases isolate visible movement but give little reason to distinguish the two actions.")):
        record=root/"encoder_ablation"/slug/"independent_scores.json"
        if record.is_file():
            study=json.loads(record.read_text());c=study["groups"]["all"]["primary_vs_comparator"]
            names=("Geometric rule","direct gate") if slug=="recovery_third" else ("Both cameras","measured fingers")
            rows.append(row(title,f"{names[0]} {c['a']}/{c['n']}, {names[1]} {c['b']}/{c['n']}. Paired gains and losses {c['wins']} and {c['losses']}.",explain))
    tree=root/"encoder_ablation/recovery_timing/independent_scores.json"
    if tree.is_file():
        g=json.loads(tree.read_text())["groups"]["all"];p=g["primary"];v=g["models"]["angle_true"]
        rows.append(row("One policy choosing when to recover",f"Geometry {p['a']}/{p['n']}, direct {p['b']}/{p['n']}. Geometry chose {v['early']} early retries and {v['late']} late retries.",
            "Always acting early solved 35/54 and an oracle could solve 36. The same trained model acts at both observed times, differentiating through three measured final outcomes. At most one recovery is allowed."))
    expanded=root/"encoder_ablation/recovery_surprise/independent_scores.json"
    if expanded.is_file():
        if not (root/"reader/timing-failures.pdf").is_file():
            from terminal_failures import build as draw_failures
            draw_failures(root)
        x=json.loads(expanded.read_text());g=x["groups"]["all"];p=g["primary"];n=x["new_disturbances"]["all"]["primary"]
        a=g["models"]["always_early_retry"]["goals"];b=g["models"]["always_carry"]["goals"]
        rows.append(row("Unified timing including late disturbances",f"Signed geometry {p['a']}/90, direct {p['b']}/90, always retry early {a}/90, always carry {b}/90. On the 36 new disturbance cases: geometry {n['a']}, direct {n['b']}.",
            "The same early camera, fingers, commands, and goal can precede distinct late outcomes. The expanded model sees 60 source trees. A late retry was uniquely successful on only one of them."))
    template=Path(__file__).with_name("morning_brief.html").read_text()
    if not expanded.is_file():
        for start,stop in (("<!--union-link-->","<!--end-link-->"),("<!--union-photo-->","<!--end-photo-->")):
            left,tail=template.split(start,1)
            template=left+tail.split(stop,1)[1]
    out=root/"reader"/"morning-brief.html"
    out.write_text(template.replace("<!--rows-->","".join(rows)))
    return out


if __name__=="__main__":build(Path(sys.argv[1]))

