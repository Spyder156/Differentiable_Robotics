"""Render the study's verified local results as a self-contained landing page."""
import argparse
from html import escape
import json
from pathlib import Path
import time
from plot_held import plot


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def table(columns, rows):
    heads = "".join(f"<th>{escape(x)}</th>" for x in columns)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{heads}</tr></thead><tbody>{body}</tbody></table></div>'


def overview(root):
    fit = read(root / "fitting_comparison.json")
    sensors = read(root / "sensor_factorial/scores.json")
    mug = read(root / "mug_evidence/scores.json")
    progress = read(root / "native/progress.json")
    contrasts = read(root / "native/comparisons.json").get("contrasts", {})
    title = "Learning where a robot should change its intention"
    blocks = [f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title>
<style>*{{box-sizing:border-box}}html{{background:#f4f3ed;color:#172923;font:17px/1.52 system-ui,sans-serif}}body{{max-width:970px;margin:auto;padding:36px 24px 80px}}header{{border-bottom:2px solid;padding-bottom:20px}}h1{{font:600 clamp(35px,6vw,65px)/1.02 Georgia,serif;letter-spacing:-.035em;max-width:830px;margin:8px 0 20px}}h2{{font:600 31px/1.2 Georgia,serif;margin:35px 0 10px}}p{{max-width:80ch;margin:10px 0}}li{{padding:4px 0}}a{{color:#145d4c}}small,figcaption{{color:#52635b}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}.scroll{{overflow-x:auto}}td,th{{padding:8px 13px 8px 0;text-align:left;border-bottom:1px solid #b6bdb3}}th{{font-size:.86em}}.links{{display:flex;flex-wrap:wrap;gap:8px}}.links a{{background:white;border:1px solid #b1b9ad;border-radius:5px;text-decoration:none;padding:8px 11px}}svg{{width:100%;height:auto;max-width:700px}}.caution{{border-left:4px solid #bb812f;padding-left:12px}}.finding{{border-left:4px solid #338362;padding-left:12px}}.weak{{border-left:4px solid #a94b46;padding-left:12px}}</style>
<header><small>Mecka · Action Tokenisation · LIBERO miniature study</small><h1>{title}</h1><p>Can a goal-conditioned robot learn a space where a change in direction tells it when to issue a new action chunk? The test is whether those choices improve what the robot actually finishes with the same planning budget.</p></header>"""]
    links = [
        ("native/reader/index.html", "Watch autonomous rollouts"),
        ("native/reader/cases.html", "Compare the same starting scene"),
        ("training/index.html", "Scrub observations and intentions"),
        ("mug_evidence/index.html", "Inspect paired mug images"),
        ("no_prior/index.html", "Test the previous-command shortcut"),
        ("native/no_prior_confirmation/reader/index.html", "View independent replication"),
        ("object_evidence/index.html", "Explore other objects"),
        ("return/index.html", "Trace terminal reward"),
        ("return_gate/index.html", "Test learned timing"),
        ("queue_clock/reader/index.html", "Isolate timing on a frozen command policy"),
        ("allocation60/index.html", "Inspect six flexible openings in 60 controls"),
        ("intention_parts.json", "Inspect component substitutions"),
        ("native/comparisons.json", "Paired outcome data"),
        ("native/no_prior/verified.json", "Previous-action control"),
        ("extra.archived.json", "Matched training control"),
    ]
    blocks.append('<nav class="links" aria-label="Study readers">' + "".join(
        f'<a href="{path}">{label}</a>' for path,label in links if (root / path).exists()) + '</nav>')
    if (root/"allocation60/verified.json").is_file():
        blocks.append('<h2>What the overnight run established</h2><p><b>Task outcomes trained the robot to change when it plans.</b> In the six-openings-per-sixty test, the learned geometric clock changed 58–69% of its original schedules. It solved 37/88 held deployments, alongside 38/88 for a conventional direct gate. Training changed timing without a measurable improvement in task completion.</p><p><b>The replicated gain was in the action decoder’s inputs.</b> Removing the previous-command channel raised the familiar-plus-long confirmation score from 33/96 to 54/96. The gain occurred on familiar tasks. The ten long instructions remained the common failure across the study.</p>')
    examples=read(root/"reruns/selection.json").get("examples",[])
    if examples:
        blocks.append("<details><summary>Open four synchronized Rerun recordings</summary><p>Each file contains both cameras and both clocks on the same physical start. Chunk colors mark real boundaries. The first three principal components trace the mixed state in space. The fourth has its own time series. The controller uses all 96 dimensions. These examples were selected by outcome.</p><ul>")
        for e in examples:
            a="solved" if e["fixed"] else "failed"
            b="solved" if e["geometry"] else "failed"
            blocks.append(f'<li><a href="reruns/{escape(e["file"])}">{escape(e["instruction"])}</a> · fixed {a}, geometry {b}</li>')
        blocks.append("</ul></details>")
    blocks.append("""<h2>One forward pass</h2><ol>
<li><b>Observe.</b> Exterior and wrist cameras, measured arm and finger positions, the preceding applied command and the instruction describe the current tick. The compact motor uses a pretrained visual front end.</li>
<li><b>Mix.</b> The causal mixer produces a 96-coordinate state. It can use the observations already available when the action is due.</li>
<li><b>Choose when to issue.</b> Both clocks buy two issues per full twenty controls. Fixed timing opens at 0 and 10. Geometric timing opens at 0 and chooses the second opening between 5 and 15 from the change in the mixed trajectory’s direction. Geometry uses all 96 coordinates.</li>
<li><b>Execute.</b> One readout plays the next command from an ordered forecast. The other holds a learned intention until the next opening and reads it with fresh observations at every tick. The main pair shares a queued proposal. A separate pair trains the action readout directly to check that design choice.</li>
<li><b>Learn.</b> Imitation scores every command through the chunk. Averaging errors inside each chunk, then over chunks, gives a three-control grasp as much total weight as a seventeen-control carry. A separate experiment learns from the actual terminal task outcome of sampled robot attempts.</li></ol>""")
    blocks.append("<h2>Did the robot finish the task?</h2>")
    warm=read(root/"native/scores/warm_fixed_11_9600.json")
    if warm:
        known=warm["familiar-short"]
        novel=warm["unseen-long"]
        blocks.append(f'<p><b>Starting controller, fixed timing.</b> It completed {known["goals"]}/{known["n"]} familiar-task starts and {novel["goals"]}/{novel["n"]} starts on the ten excluded long instructions. Each task used two enrolled initial layouts.</p>')
    if progress:
        blocks.append(f'<p>Archive at {escape(progress["utc"])} · {progress["verified"]:,} / {progress["expected"]:,} verified deployments in the main evaluation.</p>')
    rows = []
    for key,label in [
        ("5400_geo_minus_fixed_intent_pooled","Geometry vs fixed openings, live intention"),
        ("5400_geo_minus_fixed_command_pooled","Geometry vs fixed openings, queued commands"),
        ("5400_intent_minus_command_geo_pooled","Live intention vs queued commands, geometric timing"),
        ("chunk_minus_frame_pooled","Equal chunk vs equal frame weight, identical openings"),
        ("pg_minus_bc_pooled","Terminal reward vs imitation, fixed timing"),
        ("direct_intent_minus_command_geometry","Direct live intention vs direct queued commands"),
        ("direct_command_fixed_minus_warm","Independent queued decoder vs starting controller"),
        ("removed_minus_normal_pooled","Remove vs keep previous command, eight-instruction pilot"),
        ("confirm_removed_minus_normal_pooled","Remove vs keep previous command, independent 32-instruction confirmation"),
    ]:
        for band,name in [("all","All tasks"),("unseen-long","Held long tasks")]:
            result=contrasts.get(key,{}).get("groups",{}).get(band)
            if result:
                n=result["paired"]; a,b=result["arm_goals"]; lo,hi=result["percentile_95"]
                rows.append((label, name, f"{a}/{n}", f"{b}/{n}", f'{100*result["risk_difference"]:+.1f} [{100*lo:+.1f}, {100*hi:+.1f}]'))
    if rows:
        if plot(root,contrasts):
            blocks.append('<figure style="margin:16px 0"><a href="native/held-effects.pdf"><img style="max-width:100%;height:auto" src="native/held-effects.png" alt="Paired success differences with 95 percent intervals on completed comparisons"></a><figcaption>Each dot is a paired difference. Green and red intervals exclude zero. Amber intervals include zero. The exact counts appear below. Click the figure for the PDF.</figcaption></figure>')
        blocks.append(table(["Comparison","Tasks","First","Second","Difference in points [95%]"],rows))
        blocks.append("<small>Matched simulator starts. Intervals resample instructions and, for three-seed comparisons, training seeds. Repeated seeds use the same physical layouts.</small>")
        if "confirm_removed_minus_normal_pooled" in contrasts:
            blocks.append('<p class="finding"><b>Independent replication.</b> On 32 instructions excluded from the pilot, removing the previous-command channel improved autonomous completion by 21.9 points. All three seeds improved. Target lifts were nearly equal, 52/93 versus 53/93 eligible cases. The completion gain came from familiar instructions. Both models scored 0/24 on long tasks.</p>')
    else:
        blocks.append('<p class="caution">The paired outcome table fills when both arms finish their complete registered panels. Demonstration errors below measure a different question.</p>')
    if fit and sensors:
        blocks.append("<h2>What does the model learn on demonstrations?</h2>")
        rows=[]
        for n in (300,1800,5400):
            r=fit[str(n)]["primary_intention_minus_command_arm_mae"]; w=fit[str(n)]["intention_chunk_minus_frame_arm_mae"]
            rows.append((f"{n:,}",f'{r["command"]:.4f}',f'{r["intention"]:.4f}',f'{w["delta"]:+.5f}'))
        blocks.append(table(["Extra updates","Queued arm error","Live intention arm error","Chunk − frame weighting"],rows))
        blocks.append("""<p class="finding">The live decoder predicts expert commands more accurately as training continues. This comparison averages instructions across three training seeds.</p>
<p class="weak">The expert’s previous command is a strong shortcut. On fixed-ten histories, copying it achieves 0.02333 arm error. The mature live decoder gets 0.02638. Holding the previous command at its opening value raises the decoder’s error to 0.07803. At the exact ticks when the expert switches the gripper, the decoder misses the new sign 52.7% of the time.</p>""")
    if (root/"no_prior/model_verified.json").exists():
        blocks.append('<p>We then retrained both ways on identical batches. Removing the previous command raised fixed-timing arm error from 0.02564 to 0.07110 on familiar expert trajectories and from 0.06859 to 0.18793 on excluded long ones. The refit used the measured arm pose more. Freezing both cameras between openings still had little measurable effect on this error.</p>')
    if (root/"return.archived.json").exists():
        blocks.append('<h2>Can the final task outcome teach timing?</h2><p class="finding">Same-start attempts that ended differently produced a real gradient into the mixer. The token-only experiment had 158 such pairs out of 432. A second experiment learned both when to issue an intention and which intention to issue. The only reward was whether the physical task ended successfully.</p>')
        blocks.append(table(["Held outcome test","Training or timing choice","Completed tasks"],[
            ("Train intention · 44 starts × 3 fits","Terminal reward","58 / 132"),("","Continued imitation","54 / 132"),("","Unchanged starting motor","21 / 44"),
            ("Train intention and timing · 44 new starts × 3 fits","Geometric gate","60 / 132"),("","Direct gate","61 / 132"),("","Same geometric issuer, fixed timing","65 / 132")]))
        blocks.append('<p class="caution">The physical reward reaches the timing model. On the held starts, geometric timing did not improve success. Each live gate had one successful task after a confirmed drop and regrasp.</p>')
    if (root/"queue_clock/verified.json").exists():
        blocks.append('<h2>What if only the clock can change?</h2><p>We froze the stronger ordered command policy. Only the private temporal mixer and clock readout learned from terminal outcomes. Independent replay reproduced every held command, token and ordered forecast under the same calendar. Sixty diagnostic rollouts exposed a frozen-gradient configuration error before the formal runs. They were excluded. All six formal fits updated the clock mixer.</p>')
        blocks.append(table(["Frozen queued motor · reward-excluded starts","Completed tasks"],[("Signed geometric timing","56 / 132"),("Direct state timing","59 / 132"),("Same-budget source-sampled timing","54 / 132"),("Fixed ten controls · one shared physical reference","21 / 44")]))
        blocks.append('<p class="caution">Geometric minus direct timing was −2.3 percentage points, with a paired 95% interval of −9.1 to +3.0. Each full twenty-control block allowed two openings. This experiment tests local cut placement.</p>')
    if (root/"allocation60/verified.json").exists():
        blocks.append('<h2>Can the robot save planning calls during a carry?</h2><p>In this test the six calls in sixty controls could be spaced one to twenty controls apart. The two learned clocks used the same strong frozen motor. They could spend several calls close together and compensate elsewhere in the sixty-control block.</p>')
        blocks.append(table(["Timing choice","Held task completions"],[("Signed geometry","37 / 88"),("Direct state","38 / 88"),("Source-sampled calendar","38 / 88"),("Fixed · one shared reference","20 / 44")]))
        blocks.append('<p class="caution">The signed clock changed 58–69% of its initial schedules under identical random draws. It gained four goals and lost five versus the direct gate. The paired difference was −1.1 points [−11.4,+11.4]. Both seeds used exactly six calls in every complete block. A neutral clock already has uneven spending across the twenty-control subdivisions in 75.6% of blocks.</p><figure style="margin:12px 0"><a href="allocation60/index.html"><img style="max-width:100%;height:auto" src="allocation60/six_openings.png" alt="Actual opening ticks across three subdivisions of 60 controls"></a><figcaption>Observed schedules from the wider-budget study. Open the figure for camera footage and the selection rule.</figcaption></figure>')
    if mug:
        q=mug["models"]["intention_11_5400"]["macro"]
        blocks.append(f"""<h2>Does the mixer see the mug being left behind?</h2><p>We replayed twelve held mug attempts. In {mug['qualified']} a grasp qualified for the paired rendering. We held the robot, history and goal fixed, moved only the mug back and rendered both views again. These action tapes came from a separate policy.</p>""")
        blocks.append(table(["Image comparison","Change in 96-D turn","Change in arm command","Gripper flips"],[(name,f'{q[k]["turn_distance"]:.3f}',f'{q[k]["arm_mae"]:.5f}',f'{q[k]["jaw_changed"]:.0%}') for k,name in [("left","Mug left behind"),("shift","Image shifted one pixel"),("sham","Same scene rendered again")]]))
        blocks.append('<p class="caution">For this mature seed the representation responds to the mug. A one-pixel shift also produces a sizable response. These single-tick measurements leave autonomous recovery to the rollout experiment.</p>')
    parts=read(root/"intention_parts.json").get("summary",{})
    if parts:
        blocks.append("<h2>What does a held intention actually control?</h2><p>At two physical ticks we kept the current observation fixed and substituted the previous intention in one part of the decoder at a time. The numbers show the mean absolute change in six arm outputs for the very next command, averaged over tasks.</p>")
        blocks.append(table(["Control tick","Eligible","Replace stored forecast","Replace feedback code","Replace both"],[
            (tick,f'{r["reached"]}/{r["enrolled"]}',*(f'{r[k]["task_macro_arm_mae"]:.3f}' for k in ("replace_program","replace_feedback_code","replace_both"))) for tick,r in parts.items()]))
        blocks.append("<p>Both paths change the command. Replacing both often yields a smaller change than replacing the forecast alone, showing that the feedback path can counteract part of the stored command. Task completion under whole-intention substitution is measured separately in the native rollout archive.</p>")
    blocks.append("</html>")
    target=root/"index.html"
    tmp=target.with_suffix(".working")
    tmp.write_text("\n".join(blocks))
    tmp.replace(target)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",type=Path)
    parser.add_argument("--follow",action="store_true",help="Refresh while verified rollouts arrive.")
    args=parser.parse_args()
    while True:
        overview(args.study)
        if not args.follow or (args.study/"worker/retired.json").is_file():
            break
        time.sleep(90)
