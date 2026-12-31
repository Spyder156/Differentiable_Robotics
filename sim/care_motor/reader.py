"""Build a portable local paired-evidence reader from checksum-verified native trials."""
from pathlib import Path
import html,json,sys
from PIL import Image,ImageDraw
import numpy as np

def film(paths,out):
    traces=[]
    for p,name in paths:
        with np.load(p) as z:
            t=z['frames'] if 'frames' in z else z['ticks']; outcome=z['success'] if 'success' in z else z['goal']; traces.append((name,t,z['front'].copy(),z['wrist'].copy(),bool(outcome)))
    frames=[]
    for t in range(0,max(x[1][-1] for x in traces)+1,4):
        image=Image.new('RGB',(260*len(traces),180),'#f6f5ee');dr=ImageDraw.Draw(image)
        for j,(name,ts,front,wrist,goal) in enumerate(traces):
            k=max(0,np.searchsorted(ts,t,side='right')-1)
            for cam,pixels in enumerate([front[k],wrist[k]]):
                image.paste(Image.fromarray(pixels).resize((128,128)),(260*j+128*cam,20))
            dr.text((260*j+2,1),name,fill='#1c3330')
            dr.text((260*j+2,152),f'Control {ts[k]}  '+('completed' if goal and k==len(ts)-1 else ''),fill='#1c3330')
        frames.append(image)
    frames[0].save(out,save_all=True,append_images=frames[1:],duration=180,loop=0,quality=79,method=2)

def main(root):
    scores=json.loads((root/'scores.json').read_text()); dest=root/'reader';dest.mkdir(exist_ok=True)
    rows=scores['rows']; reference='stock';target='sensory'
    table='<table><tr><th>Motor</th><th>Familiar tasks</th><th>Excluded tasks</th><th>Paired gains / losses vs continued stock, familiar</th></tr>'
    names={'parent':'Original 38,400-update checkpoint','stock':'Continued ordinary OpenPI','residual':'Zero-write mixer, action loss','sensory':'Zero-write mixer, action + sensory loss','blind_plan':'Same sensory model, prior plan values erased'}
    for arm,title in names.items():
        a,b=(scores['score'][k][arm] for k in ('familiar','excluded'))
        table+=f'<tr><td>{title}</td><td>{a["success"]}/{a["n"]}</td><td>{b["success"]}/{b["n"]}</td><td>{a["gains"]} / {a["losses"]}</td></tr>'
    table+='</table>'
    parts=[]
    for diff,tag in ((1,'Gain'),(-1,'Loss'),(0,'Matched endpoint')):
        opts=[r for r in rows if r['arms'][target]['success']-r['arms'][reference]['success']==diff]
        if not opts:continue
        r=opts[0];key=f"{r['suite']}_t{r['task']:02d}_i{r['init']}_nominal"
        folder=root/'native'/str(r['seed']);name=f'paired_{diff}.webp'
        film([(folder/f'{key}_{a}_at8.npz',names[a]) for a in (reference,target)],dest/name)
        parts.append(f'<figure><figcaption>{tag}. {html.escape(key)}, seed {r["seed"]}. First archived case in this endpoint category. Exterior and wrist views, sampled every six controls.</figcaption><img src="{name}"></figure>')
    body=f"""<!doctype html><meta charset="utf-8"><title>Measured motion in OpenPI</title>
<style>body{{max-width:850px;margin:48px auto;font:18px/1.55 system-ui;color:#1f3735;background:#fafaf6}}h1,h2{{line-height:1.15}}table{{border-collapse:collapse;width:100%;font-size:15px}}td,th{{padding:10px;text-align:left;border-bottom:1px solid #c6d4ce}}figure{{margin:30px 0}}img{{width:min(100%,760px)}}a{{color:#00655e}}</style>
<h1>Can an OpenPI motor use measured motion to improve its next action sequence?</h1>
<p>Each policy sees an exterior camera, a wrist camera, the instruction and the current robot state. The residual mixer also observes five recent frames, measured changes in pose and gripper opening, and the final two commands of the previously issued plan. It adds a learned correction to the existing visual tokens. At initialization its write is exactly zero.</p>
<p>All policies issue ten ordered commands and execute eight before replanning. The sensory objective asks the mixer to predict which image regions will change and how the arm will move over four controls. The target future frame is visible only during training. Source training uses prior plans from the frozen parent. During each physical rollout the policy reads its own actual previous plan.</p>
<figure><a href="architecture.pdf"><img src="architecture.png" alt="Actual exterior and wrist observations, temporal mixer and zero-initialized update to existing OpenPI tokens"></a><figcaption>Architecture and training signals. Select the figure for the vector PDF.</figcaption></figure><h2>Whole-task completion</h2>{table}<p>The 240 paired executions represent three fit seeds on 80 distinct simulator starts. Every treatment uses the same starting conditions and deterministic diffusion noise at the same control indices. The ten excluded LIBERO-10 instructions were held out of this miniature’s action training.</p>
<h2>Watch the matched starts</h2>{''.join(parts)}<p><a href="../scores.json">All paired trials and source metrics</a> · <a href="../protocol.json">Registered design</a> · <a href="../verified.json">Verification</a></p>"""
    body += '<h2>What does correct action order contribute to a forecast?</h2><p>We kept each observed scene, measured motion and all four visible proposed commands unchanged, then reversed just their order. We repeated the comparison across 2,091 validation windows and 28 instructions. The table shows the change in standardized camera prediction error under a paired task bootstrap. Reversing the six commands outside the forecast head’s input changed every score by exactly zero.</p><table><tr><th>Visual target</th><th>Seed</th><th>Four-command reversal, change in error [95% task interval]</th></tr>'
    for file in sorted((root/'forecast_order').glob('*.json')):
        result=json.loads(file.read_text());value=result['result']['four-flow-steps/camera']['results']['reverse_first_four']
        lo,hi=value['task_interval']
        body+=f'<tr><td>{result["variant"]}</td><td>{result["seed"]}</td><td>{value["change_vs_intact"]:+.5f} [{lo:+.5f}, {hi:+.5f}]</td></tr>'
    body+='</table><p>These outcomes measure sensitivity to command order on previously recorded trajectories. Native task completion tests whether any predictive gain also helps the robot finish its instruction.</p>'
    physical=json.loads((root/'stages/results.json').read_text())['panels']['strict']['familiar']
    body+='<h2>Where did the motor differences appear physically?</h2><p>A passive simulator replay checked every previously recorded action. Stage attribution requires identical initial conditions, all robot states, both cameras at each tick, terminal goal and duration. Only tasks whose placement clause names a movable target enter the table. Bilateral pad contact measures grasp. Held lift requires the same grasped object to rise more than 25 mm above its reset height.</p><table><tr><th>Comparison</th><th>Exact target pairs / enrolled</th><th>Grasps, stock / residual</th><th>Held lifts, stock / residual</th><th>Completed goals, stock / residual</th></tr>'
    for arm,study in physical.items():
        a,b=study['stages']['stock'],study['stages'][arm]
        body+=f'<tr><td>{arm}</td><td>{study["named_pair"]}/{study["enrolled"]}</td><td>{a["target_grasp"]} / {b["target_grasp"]}</td><td>{a["target_lift"]} / {b["target_lift"]}</td><td>{a["goals"]} / {b["goals"]}</td></tr>'
    body+='</table><p>On instructions with several targets these indicators mean at least one named target. They identify progress reached in replay. They cannot establish which individual command caused a later failure. <a href="../stages/results.json">All discordant endpoints, physical failure stages and parity exclusions</a>.</p>'
    foundation=json.loads((root/'foundation/scores.json').read_text())
    direction=json.loads((root/'direction/scores.json').read_text())
    body += '<h2>A signed prediction of the next sensory change</h2><p>The magnitude target assigns one value to each of 32 visual regions. The direction target keeps eight signed coordinates of motion in each region. A separate 16-start cohort at layouts 9 and 37 compares both variants and a fixed8 stock continuation. Each seed selected its candidate on source demonstrations before these native outcomes.</p><table><tr><th>Training and readout</th><th>Familiar</th><th>Excluded</th></tr>'
    for key,label in (('stock','Continued stock'),('sensory','Region magnitudes'),('direction','Signed regional changes'),('source_selected','Source-selected target per seed')):
        a,b=(direction['score'][k][key] for k in ('familiar','excluded'))
        body+=f'<tr><td>{label}</td><td>{a["success"]}/{a["n"]}</td><td>{b["success"]}/{b["n"]}</td></tr>'
    body+='</table><p><a href="../direction/source_lock.json">Frozen source selection and weight hashes</a> · <a href="../direction/scores.json">All matched directional trials</a></p>'
    body+='<h2>Transfer to the released foundation motor</h2><p>Here the full released pi05_libero checkpoint runs unchanged. A separate two-camera network proposes a bounded correction to its ten ordered outputs. Three source fit seeds compare action supervision alone and action plus sensory supervision. A source-only selector chooses the residual strength, including zero. A zero coefficient uses the exact stock trajectory from that same start. This released motor may have seen all four LIBERO suites.</p><table><tr><th>Output correction</th><th>Source-selected strength</th><th>Familiar cohort</th><th>LIBERO-10</th></tr>'
    for name,(x,n,y,m) in sorted(foundation['groups'].items()):
        aux=(root/'foundation/fit'/f'{name}.json')
        strength=json.loads(aux.read_text())['alpha'] if aux.exists() else int(name.startswith('full'))
        body+=f'<tr><td>{name.replace("_"," ")}</td><td>{strength:g}</td><td>{x}/{n}</td><td>{y}/{m}</td></tr>'
    body+='</table><p><a href="../foundation/scores.json">Foundation physical trials and exact zero-correction aliases</a></p>'
    gate=root/'consequence'
    lock=json.loads((gate/'weights_lock.json').read_text())
    body+='<h2>Learning when to correct from actual consequences</h2><p>Two warm OpenPI motors propose ten ordered controls under the same diffusion noise. At a source-selected opportunity, the learner may execute 0%, 50% or 100% of their arm-command difference for the next six planning calls. The base is the stronger continued stock motor. A second learned readout also sees the ordered difference between both current proposals. During training, the utility targets are the completed native goals of three physically executed, same-prefix futures.</p>'
    tr,va=lock['source'],lock['validation']
    body+=f'<p>Source evidence covered {tr["enrolled"]} enrolled train decisions, including {tr["eligible"]} strict reached decisions and {tr["differing"]} with different branch returns. Validation had {va["enrolled"]} enrollments and {va["differing"]} informative decisions. Both policies select a threshold using validation outcomes only.</p>'
    for sp,title in (('test','One correction opportunity, then back to stock'),('repeat','Frozen policy at repeated opportunities')):
        val=json.loads((gate/f'{sp}_scores.json').read_text())['outcomes']
        body+='<h3>'+title+'</h3><table><tr><th>Choice</th><th>Familiar goals</th><th>Excluded goals</th><th>Familiar gains / losses vs stock</th><th>Familiar half / full corrections</th></tr>'
        for m,label in [('0','Always stock'),('1','Always full correction'),('context','Learned context'),('plan','Learned context and plan discrepancy')]:
            a,b=val['familiar'][m],val['held'][m]
            body+=f'<tr><td>{label}</td><td>{a["goals"]}/{a["n"]}</td><td>{b["goals"]}/{b["n"]}</td><td>{a["gains"]} / {a["losses"]}</td><td>{a["strengths"]["0.5"]} / {a["strengths"]["1.0"]}</td></tr>'
        body+=f'</table><p><a href="../consequence/{sp}_scores.json">Matched starts, actual choices and task-cluster intervals</a></p>'
    body+='<p>At the repeated deployment, a fresh decision is made every 48 observed controls after the original eligibility tick. The source experiment trained only the single-window intervention. Each treatment queries both motor candidates and executes eight controls per paid sequence. The two motor networks increase inference work even when the selected blend is zero.</p>'
    dose=json.loads((gate/'dose_scores.json').read_text())['test']['panels']['familiar']
    body+=f'<h3>The full correction-strength menu</h3><p>Constant zero, half and full correction reached {dose["constant_goals"][0]}, {dose["constant_goals"][1]} and {dose["constant_goals"][2]} familiar goals on the same {dose["n"]} seed–starts. Applying the plan-aware policy’s dose frequencies at random within each suite and seed would yield {dose["plan"]["suite_seed_matched_random_expected"]:.1f} goals in expectation. Choosing the best of three known terminal outcomes separately at every start would reach {dose["hindsight_best_constant_per_episode"]}. That hindsight bound requires unavailable future information. <a href="../consequence/dose_scores.json">All fixed-strength results</a>.</p>'
    tab=json.loads((gate/'test_scores.json').read_text())
    for diff,title in ((1,'Recovered completion'),(-1,'Lost completion'),(0,'Matched completion status')):
        match=next((r for r in tab['rows'] if r['arms']['plan']['goal']-r['arms']['0']['goal']==diff and any(x>0 for x in r['arms']['plan']['selected'])),None)
        if match is None:continue
        key=f"{match['suite']}_t{match['task']:02d}_i{match['init']}"
        base=gate/'test'/str(match['seed']);name=f'corrected_{diff}.webp'
        film([(base/f'{key}_0.npz','Continued stock'),(base/f'{key}_plan.npz','Return-trained correction')],dest/name)
        body+=f'<figure><figcaption>{title} on {key}, seed {match["seed"]}, selected strength {match["arms"]["plan"]["selected"][0]}. First intervened scene in this endpoint category.</figcaption><img src="{name}"></figure>'
    (dest/'index.html').write_text(body)
if __name__=='__main__':main(Path(sys.argv[1]))
