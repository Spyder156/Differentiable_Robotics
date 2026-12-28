"""Create one short entry point without modifying any already sealed experiment."""
from pathlib import Path
from html import escape
import hashlib
import json
import sys


def load(path):
    return json.loads(path.read_text())


def n(v):
    return f"{int(v['sum'])}/{v['n']}"


def build(root):
    physical=load(root/"scores.json")
    adaptive=load(root/"adaptive/scores.json")
    utility=load(root/"utility/scores.json")
    channels=load(root/"channels/scores.json")
    joint=load(root/"joint_fit/scores.json")
    ablate=load(root/"joint_channels/scores.json")
    tests=[]
    for seed,scope in ((11,"primary"),(22,"replication")):
        compare=lambda source,methods: " · ".join(n(source[m]["success"])for m in methods)
        tests.append(dict(seed=seed,
            contact=compare(physical["tables"][scope],("smooth_touch","smooth_touch_late")),
            continuous=compare(adaptive["tables"][scope],("sensor","constant")),
            utility=compare(utility["tables"][scope],("utility_sensor","source_best")),
            swap=compare(channels["totals"][scope],("ema_raw","ema_ema","raw_raw")),
            train=compare(joint["totals"][f"{seed}/primary"],("trained_ema_raw","trained_ema_ema","trained_raw_raw")),
            reuse=compare(ablate["totals"][str(seed)],("trained_ema_raw","ablate_ema_ema","ablate_raw_raw"))))
    studies=[
      ("contact",504,"Fast frames at first contact","Immediate 16-frame window, then the same window twenty controls later.","index.html"),
      ("continuous",252,"Motor-loss-trained camera gain","A learned regional gain, then the source-selected constant.","adaptive/index.html"),
      ("utility",252,"Source action-cost router","A causal bandwidth choice, then the source-selected constant.","utility/index.html"),
      ("swap",144,"Arm and jaw swap at deployment","One frozen motor. Smoothed arm + current jaw, both smoothed, both current.","channels/index.html"),
      ("train",400,"Jointly trained ACT","Three separately trained, matched motors. Split, both smoothed, both current. The table shows the 360 primary trials; the 40 drawer supplement trials are in the report.","joint_fit/index.html"),
      ("reuse",72,"Same trained weights, alternative channels","One trained split checkpoint. Its normal split, both smoothed, both current. 72 new trials plus 36 previously registered normal-split trajectories.","joint_channels/index.html")]
    rows="".join('<tr><td><a href="'+page+'">'+escape(name)+'</a><small>'+str(ntr)+' new trials</small></td><td>'+escape(desc)+'</td><td>'+tests[0][k]+'</td><td>'+tests[1][k]+'</td></tr>'for k,ntr,name,desc,page in studies)
    lower=load(root/"channels/rows.json")
    switches=[]
    for seed in (11,22):
        rr=[r for r in lower if r["seed"]==seed]
        paths=[r["prefix"]["ema_ema vs raw_raw"]for r in rr]
        arm_first=sum(v["first_arm"]is not None and (v["first_jaw"]is None or v["first_arm"]<v["first_jaw"])for v in paths)
        switches.append(f"{arm_first}/{len(rr)}")
    total=sum(v[1]for v in studies)
    body=f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Visual timescales in robot control</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#f7f6ef;color:#23382e;font:16px/1.49 system-ui}}main{{max-width:1050px;margin:auto;padding:38px 24px 65px}}h1,h2{{font-family:Georgia,serif;font-weight:400;line-height:1.08}}h1{{font-size:clamp(39px,6vw,68px);max-width:880px}}h2{{font-size:32px}}p{{max-width:88ch}}a{{color:#1d5b43}}figure{{margin:24px 0}}figure img{{width:100%;height:auto}}figcaption,small{{color:#56645a;font-size:.84rem}}table{{width:100%;border-collapse:collapse}}td,th{{text-align:left;vertical-align:top;border-bottom:1px solid #afbcad;padding:9px 7px}}td:first-child{{max-width:245px}}td:nth-child(2){{max-width:365px}}td:nth-child(3),td:nth-child(4){{white-space:nowrap}}small{{display:block}}.scroll{{overflow-x:auto}}.links{{display:flex;flex-wrap:wrap;gap:12px}}@media(max-width:550px){{main{{padding:18px 12px 40px}}table{{min-width:670px}}}}
</style></head><body><main><h1>Which parts of manipulation need a fast camera?</h1>
<p>A camera embedding can retain fine visual changes or average them over time. We tested whether the arm and gripper benefit from different choices. Each comparison used the same physical starts, two fitted motor seeds, and LIBERO's actual task-success criterion. Across six registered panels we ran <strong>{total:,} distinct scored trajectories</strong>.</p>
<p>On the original motor, switching from a smoothed camera to the current frame first changed the arm command on <strong>{switches[0]} and {switches[1]}</strong> starts across the two fits. That observation motivated the fresh test of training one shared ACT with slow vision for its arm and current vision for its jaw.</p>
<figure><a href="joint_fit/design.pdf"><img src="joint_fit/design.png" alt="Shared ACT, visual timescale assignment and primary native task completions"></a><figcaption>One shared decoder learns the two channel readings against ordered demonstration actions. Open the figure for a printable PDF.</figcaption></figure>
<h2>Actual task completions</h2><p>Read each results cell in the controller order given in its row. Each fraction is native successes divided by attempts. Each link opens both robots' actual camera replay and the numerical evidence.</p><div class="scroll"><table><thead><tr><th>Experiment</th><th>Compared controllers, in order</th><th>Fit 11</th><th>Fit 22</th></tr></thead><tbody>{rows}</tbody></table></div>
<h2>What the experiments can establish</h2><p>The scored rollouts use new initial configurations of familiar instructions. The joint-fit report also audits 379 demonstrations of previously withheld tasks offline. A held lift requires two pads on the same named target while it is elevated 25 mm. Manipulation, drawer-only and mixed drawer tasks appear separately. Both fitted seeds share the physical evaluation starts.</p>
<p>The camera coordinates here are DINO scene and spatial cells projected to 17 × 32 dimensions. The control clock launches a fixed ten-action block. These studies test where visual continuity belongs within a motor; the project's full INERTIA encoder and learned action-boundary policies have their own evidence.</p>
<p class="links"><a href="joint_fit/FINDINGS.md">Joint training findings</a><a href="joint_fit/disagreements.json">Every outcome disagreement</a><a href="joint_channels/FINDINGS.md">Same-weight intervention</a><a href="channels/FINDINGS.md">First arm and jaw divergences</a><a href="FINDINGS.md">Three camera interventions</a><a href="joint_fit/native_viewer.zip">Download trained-policy replay</a></p></main></body></html>"""
    page=root/"study.html";page.write_text(body)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    signed={}
    for area in ("","channels","joint_fit","joint_channels"):
        folder=root/area;p=folder/"verified.json"
        assert sha(p)==(folder/"complete").read_text().strip()
        signed[str(p.relative_to(root))]=sha(p)
    signed["study.html"]=sha(page)
    (root/"study_receipt.json").write_text(json.dumps(dict(distinct_native=total,signed=signed),indent=2)+"\n")


if __name__=="__main__":
    build(Path(sys.argv[1]))
