"""Turn verified physical tapes and measured compute into a standalone ACT evidence page."""
import csv,html,json,subprocess
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from score import DEFAULT,read
from figures import figures
def table(head,rows):
    return '<table><thead><tr>'+''.join('<th>'+html.escape(str(v))+'</th>' for v in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table>'
def render(root):
    arms=('native','native_return','geometry_return')
    names={'native':'ACT imitation','native_return':'ACT + terminal return','geometry_return':'Causal turn + terminal return','geometry_wide':'Full-queue turn'}
    report=read(root/'results.json');figures(root,report);exp=read(root/'profiles/data_exposure.json')
    native=[x for x in report['rows'] if x['role']=='held'];rows=[]
    for x in sorted(native,key=lambda a:(a['step'],arms.index(a['arm']))):
        c=read(root/'models'/f"{x['arm']}_{x['step']}.json");v=read(root/'profiles'/f"validation_{x['arm']}_{x['step']}.json")['episode_mean']
        rows.append([f"{x['step']:,}",names[x['arm']],f"{x['success']}/{x['n']}",' / '.join(str(x['by_suite'][s]) for s in ('spatial','object','goal','10')),round(100*x['calls']/x['controls'],2),round(c['total_training_gpu_seconds']/3600,3),round(v['first10_arm'],3),f"{100*v['first10_gripper']:.1f}%"])
    html_parts=['<h1>Full-capacity ACT on 40 LIBERO instructions</h1><p>Each result counts an official whole-task solve before its native time limit. All 40 instructions occur in the 800 training demonstrations. Each policy uses the original 256 × 256 exterior and wrist images and measured robot state. The native decoder predicts 100 ordered commands.</p>',
        '<h2>Paired placement tests</h2><p>The two initial placements per instruction are 17 and 43. The same 80 starts recur at each checkpoint. Each suite contributes 20 episodes. CUDA hours cover gradient updates. The final two columns measure action error on 160 separate expert histories.</p>',
        table(['Updates','Policy','Goals','Spatial / object / goal / long solves','Calls / 100 controls','Training GPU h','First 10 arm MAE','First 10 jaw error'],rows)]
    if (root/'learning_curve.png').exists():html_parts+=['<img width="900" style="max-width:100%;height:auto" src="learning_curve.png" alt="Whole-task solves against both optimizer updates and accelerator time on the 80 paired starts.">']
    comparison=[[q['step'],names[q['arm']],names[q['reference']],q['wins'],q['losses'],f"{q['paired_pp']:.2f}",' to '.join(f'{a:.1f}' for a in q['task_bootstrap95'])] for q in sorted(report['comparisons'],key=lambda x:x['step'])]
    html_parts+=[table(['Updates','Policy','Reference','Only policy solves','Only reference solves','Difference, pp','40-task bootstrap 95%, pp'],comparison)]
    source=report['native_return_source'];srows=[]
    for step in (2500,10000,40000):
        for arm in arms:
            x=source.get(f'{step}_{arm}')
            if x:srows.append([f'{step:,}',names[arm],f"{x['solves']}/{x['episodes']}",x['actual_chunks'],x['optional_renewals']])
    html_parts+=['<h2>What reached the optimizer</h2><p>At each milestone, all three arms visit the same forty source starts. Each actual chunk in either return-trained arm carries +1 when that episode solves the whole task and −1 otherwise. Optional open/continue log probabilities attach to the active chunk. The shared divisor is 32 times the minibatch episode count. Ordinary ACT discards its native outcomes. The deterministic action generator remains fixed within a return update.</p>',
                  table(['Updates','Policy','Whole goals','Real openings','Elective clock decisions'],srows),
                  table(['Updates','Source opening draws','Unique anchors','Nonpadding 7D targets','Native / temporal image reads'],[[k,x['anchor_draws'],x['unique']['anchors'],x['nonpadding_ordered_targets'],f"{x['image_reads_native']:,} / {x['image_reads_geometry']:,}"] for k,x in exp.items()])]
    controls=report.get('same_weight_interventions',[])
    if controls:
        html_parts+=['<h2>Changing one operating point on frozen weights</h2><p>The clock comparison uses the geometric motor with its own learned timing or fixed openings every ten controls. Both use the same image history and deterministic learned latent mean at each opening. The sampling comparison uses the same frozen conventional-return motor and common Gaussian draws.</p>',table(['Motor','Condition','Reference','Goals','Reference goals','Gains / losses','Difference, pp','40-task 95%, pp'],[[names[x['arm']],x['condition'],x['reference'],x['solves'],x['reference_solves'],f"{x['wins']} / {x['losses']}",round(x['paired_pp'],2),' to '.join(f'{n:.1f}' for n in x['task_bootstrap95'])] for x in controls])]
    if (root/'profiles/inference_cost.json').exists():
        t=read(root/'profiles/inference_cost.json')
        html_parts+=['<h2>Single-policy GPU inference</h2><p>Median CUDA time in milliseconds after warmup on an RTX 4090 at batch one. Timings exclude simulation, image transfer and Python scheduling. Conventional policies sense only at opening ticks. The temporal model senses every control and scores the clock only when renewal is elective.</p>',
                     table(['Policy','Sense','Clock','100-action proposal'],[[names[a],round(v['sense']['p50_gpu_ms'],3),round(v['clock_only']['p50_gpu_ms'],3) if 'clock_only' in v else '—',round(v['proposal_only']['p50_gpu_ms'],3)] for a,v in t['arms'].items()])]
    if (root/'wide/scores.json').exists():
        w=read(root/'wide/scores.json')['methods'];html_parts+=['<h2>Can the policy use the full 100-command queue?</h2><p>The separate clock knows the official suite horizon and gets one budget for that entire horizon. It can open a new chunk after 1 to 100 steps. These fresh paired starts use placements 25 and 49. Completed widths below exclude the final observed suffix of each episode.</p>',
        table(['Policy','Goals / 80','Calls / 100','Completed gaps','≤5 controls','≥40 controls','Median gap','Longest gap'],[[names[a],v['solves'],round(v['calls_per100'],2),v['complete_interopening']['n'],v['complete_interopening']['le5'],v['complete_interopening']['ge40'],v['complete_interopening']['quantiles_0_10_50_90_100'][2],v['complete_interopening']['quantiles_0_10_50_90_100'][-1]] for a,v in w.items()])]
    if (root/'wide/actual_openings.png').exists():
        html_parts+=['<img width="1050" style="max-width:100%;height:auto" src="wide/actual_openings.png" alt="Observed opening times on the preregistered spatial task 0 layout 25, with one horizontal row per frozen motor and clock."><p>The example was fixed before the new trials. Each row begins at the same measured initial state and follows its own actual subsequent physics.</p>']
    if (root/'followup/verified.json').exists():
        extra=read(root/'followup/verified.json');html_parts+=['<h2>Source-selected follow-up</h2><p>'+html.escape(str(extra.get('selected')))+' was chosen using the preregistered 40,000-update source criterion. The complete source decision and its coverage are available below.</p>']
        if (root/'followup/scores.json').exists():
            extra_scores=read(root/'followup/scores.json');html_parts+=[table(['Method','Whole goals / 80'],list(extra_scores['success'].items()))]
        elif extra.get('result',{}).get('blocked'):html_parts+=['<p>'+html.escape(extra['result']['blocked'])+'</p>']
    if (root/'intermediate_timing/scores.json').exists():
        v=read(root/'intermediate_timing/scores.json')
        html_parts+=['<h2>Timing at 10,000 updates</h2><p>The source-triggered frozen geometric policy solved '+str(v['adaptive'])+'/80 with its learned timing and '+str(v['fixed10'])+'/80 with fixed-ten openings. Both used the identical learned motor, latent mean and history. '+str(v['exact_command_and_physics_prefixes'])+'/80 pairs generated identical commands and physical states up to their first differing opening.</p>']
    if (root/'warm/scores.json').exists():
        w=read(root/'warm/scores.json')
        html_parts+=['<h2>Waiting for a competent motor before training on returns</h2><p>Both schedules receive exactly 120 true source episodes and 15 return updates per arm. The warm schedule uses the 10,000-update motor for both first waves; the original uses 2,500 then 10,000. Both finish at 40,000 and retain every measured failure. All four policies start these fresh whole-task tests from placements 28 and 44.</p>',table(['Return arm','Warm goals / 80','Original goals / 80','Gains','Losses','Difference, pp','40-task 95%, pp'],[[names[a],v['warm'],v['original'],v['wins'],v['losses'],round(v['warm_minus_original_pp'],2),' to '.join(f'{x:.1f}' for x in v['task_bootstrap95_pp'])] for a,v in w['whole_task'].items()])]
    clip=root/'paired_spatial0_layout17.mp4'
    if clip.exists():html_parts+=['<h2>One fixed placement</h2><p>Spatial instruction 0, official layout 17, at the final checkpoint. This case was selected before its final outcomes. Both native camera images are refreshed at least every five controls and at each opening. The display keeps the latest actual frame between samples. The overlay reports the applied command and gripper sign.</p><video controls preload="metadata" src="paired_spatial0_layout17.mp4"></video>']
    files={'Run counts and paired effects':'results.json','Complete primary rollout table':'held.csv','Fixed-cadence and stochastic interventions':'held_secondary.csv','Real source likelihood changes':'profiles/acquired_law_audit.json','Exact demonstration exposure':'profiles/data_exposure.json','Original comparison protocol':'terminal_protocol.json','Wider clock protocol':'wide/protocol.json','Wider clock evidence':'wide/verified.json','Source-selected follow-up':'followup/verified.json','10k same-weight timing check':'intermediate_timing/verified.json','Warm-up study':'warm/verified.json','Checkpoint and raw-tape hashes':'checksums.json','Worker release':'worker/retired.json'}
    html_parts+=['<h2>Evidence</h2><ul>'+''.join(f'<li><a href="{rel}">{name}</a></li>' for name,rel in files.items() if (root/rel).exists())+'</ul>']
    style='body{margin:3rem auto;max-width:1160px;padding:0 1.1rem;font:16px/1.5 system-ui;color:#202731;background:#fbfaf7}h1,h2{line-height:1.18}h2{margin-top:2rem}table{border-collapse:collapse;width:100%;margin:1rem 0;display:block;overflow-x:auto}th,td{padding:.45rem .65rem;text-align:left;border-bottom:1px solid #cbc9c4}th{background:#e7e9e6}video{max-width:100%}a{color:#174d74}'
    (root/'index.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Full-capacity ACT benchmark</title><style>'+style+'</style><main>'+''.join(html_parts)+'</main></html>')

def movie(r):
    dest=r/'paired_spatial0_layout17.mp4';cid='spatial_t00_i17';tapes=[]
    for arm in ('native','native_return','geometry_return'):
        p=r/'runs/held'/arm/'40000'/(cid+'.npz')
        if not p.exists():return
        with np.load(p) as z:tapes.append({k:z[k] for k in ('selected_native_rgb','selected_native_ticks','launch','action','realq')})
    width=1024;height=3*(256*2+44);end=max(len(x['action']) for x in tapes)
    cmd=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size',f'{width}x{height}','-framerate','20','-i','-','-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(dest.with_suffix('.part.mp4'))]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE);fontpath='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf';font=ImageFont.truetype(fontpath,19) if Path(fontpath).exists() else ImageFont.load_default()
    try:
        for tick in range(end+1):
            frame=Image.new('RGB',(width,height),'#101b26');draw=ImageDraw.Draw(frame)
            for j,(x,name) in enumerate(zip(tapes,('ACT imitation','ACT + terminal return','Causal turn + terminal return'))):
                n=len(x['action']);shown=min(tick,n);idx=np.searchsorted(x['selected_native_ticks'],shown,side='right')-1;sensed=x['selected_native_ticks'][idx]
                imgs=x['selected_native_rgb'][idx];y=j*(512+44)
                for k,im in enumerate(imgs):frame.paste(Image.fromarray(im).resize((512,512),Image.Resampling.BILINEAR),(k*512,y+44))
                cmdtext='finished' if shown>=n else 'u_xyz '+','.join(f'{a:+.2f}' for a in x['action'][shown,:3])+f"   jaw {x['action'][shown,6]:+.0f}"
                draw.text((10,y+8),f"{name}   t={shown}   frame={sensed}   {'OPEN' if shown in x['launch'] else ''}   {cmdtext}",font=font,fill='white')
            proc.stdin.write(np.asarray(frame).tobytes())
    finally:proc.stdin.close()
    assert proc.wait()==0;dest.with_suffix('.part.mp4').replace(dest)
if __name__=='__main__':
    movie(DEFAULT);render(DEFAULT)
