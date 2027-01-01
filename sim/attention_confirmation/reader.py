"""Build a local paired-rollout reader directly from the verified physical traces."""
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path('/media/raghav/HardDrive1/ActionTokenisation/attention_confirmation')
NAMES = {'stock':'Released π0.5', 'frozen_025':'Frozen INERTIA · 0.25', 'joint_050':'Tuned INERTIA · 0.50',
         'frozen_050':'Frozen INERTIA · 0.50', 'joint_025':'Tuned INERTIA · 0.25',
         **{f'camera_{backbone}_{history}':f'{backbone.upper()} · {history}' for backbone in ('dino','inertia') for history in ('current','history')}}
def e(x):
    return html.escape(str(x))
def film(root, row, arms):
    dest=root/'reader';dest.mkdir(exist_ok=True)
    names=[];streams=[]
    for arm in arms:
        file=root/'native'/f'{row["key"]}_{arm}.npz'
        if not file.exists():
            file=file.parent/json.loads(file.with_suffix('.alias').read_text())['source']
        with np.load(file) as z:
            streams.append(z['frames'])
        names.append(NAMES[arm])
    frames=[]
    for t in range(max(map(len,streams))):
        image=Image.new('RGB',(192*2,len(arms)*170),(12,16,22))
        draw=ImageDraw.Draw(image)
        for j,(name,z,arm) in enumerate(zip(names,streams,arms)):
            k=min(t,len(z)-1)
            for v in (0,1):
                pic=Image.fromarray(z[k,v]).resize((144,144),Image.Resampling.LANCZOS)
                image.paste(pic,(v*192+24,170*j+23))
            label=f'{name.replace("π","pi")}    control {k*8}    '+('goal reached' if row['arms'][arm]['goal'] else 'goal missed')
            draw.text((8,170*j+5),label,fill='white')
        frames.append(image)
    file=dest/(row['key']+'.webp')
    frames[0].save(file,save_all=True,append_images=frames[1:],duration=320,loop=0,quality=78)
    return 'reader/'+file.name


def main():
    notes=json.loads((ROOT/'scores.json').read_text())
    rows=[r for r in notes['records'] if r['layout']!=31]
    primary=notes['primary']['all'];motor=primary['arms']
    parts=['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>INERTIA on released π0.5</title><style>body{max-width:920px;margin:40px auto;font:16px/1.55 system-ui;color:#14232b;padding:0 22px}h1,h2{line-height:1.2}table{border-collapse:collapse;width:100%}th,td{border-bottom:1px solid #d1dce0;padding:6px 8px;text-align:left}figure{margin:1rem 0}img{max-width:100%;height:auto}summary{cursor:pointer;font-weight:600}select{font:inherit;padding:.3em}a{color:#045f87}</style><main><h1>Does tuning INERTIA help a released robot policy?</h1>']
    parts.append('<p>Each policy observes two cameras, the instruction and measured robot motion. The frozen INERTIA encoder supplies visual tokens to a trained action correction. The tuned version also updates the final encoder block and visual projection heads. Both refine the same ten ordered commands from π0.5 and execute the first eight before querying again.</p>')
    parts.append('<h2>Whole-task completion</h2><p>Forty LIBERO instructions at four fresh starts each. The released policy had prior LIBERO training. Eighteen instructions supplied demonstrations to the new action heads. A gain of 0.50 applies half of the proposed correction to every command. Every policy queries once per eight controls until it reaches the goal or its suite horizon. Earlier completion can reduce total calls. Wall-clock times include contention on the shared GPU.</p><table><tr><th>Motor</th><th>Goals / 160</th><th>Paid proposals</th><th>Controls executed</th></tr>')
    for arm,c in motor.items():
        parts.append(f'<tr><td>{e(NAMES[arm])}</td><td>{c["goals"]} / 160</td><td>{c["calls"]:,}</td><td>{c["controls"]:,}</td></tr>')
    parts.append('</table><h2>What changed on matched starts?</h2><table><tr><th>Comparison</th><th>Gained</th><th>Lost</th><th>Net percentage points [95%]</th></tr>')
    for pair,res in primary['pairs'].items():
        a,b=pair.split('_vs_');lo,hi=res['paired95_pp']
        parts.append(f'<tr><td>{e(NAMES[a])} vs {e(NAMES[b])}</td><td>{res["rescued"]}</td><td>{res["lost"]}</td><td>{res["mean_pp"]:+.1f} [{lo:+.1f}, {hi:+.1f}]</td></tr>')
    parts.append('</table><p>Intervals resample the 40 instructions while keeping all four paired layouts from each sampled instruction together.</p><h2>Paired camera replays</h2><p>Each row shows the same physical start with exterior and wrist images at successive eight-control planner calls. A completed trajectory holds its last observed frame. Cases below show the first gain and first loss in roster order for each reference, followed by one matched-success case when available.</p>')
    selected={}
    for reference in ('stock','frozen_050'):
        for target in (1,-1,0):
            for r in rows:
                a=r['arms'];diff=a['joint_050']['goal']-a[reference]['goal']
                if diff==target and (target!=0 or a['joint_050']['goal']):
                    selected.setdefault(r['key'],r);break
    for r in selected.values():
        arms=['stock','frozen_050','joint_050'];path=film(ROOT,r,arms)
        desc=' · '.join(f'{NAMES[a]} {r["arms"][a]["goal"]}' for a in arms)
        parts.append(f'<details><summary>{e(r["key"])} — {e(r["arms"]["stock"]["prompt"])}</summary><figure><img src="{path}" alt="Paired exterior and wrist camera trajectories"><figcaption>{e(desc)}. One denotes a completed task.</figcaption></figure></details>')
    parts.append('<h2>Which camera features helped?</h2><p>All four readouts receive the same 1,536-channel representation for each of four regions per view, current robot state, measured motion and motor plan. The current-image condition repeats its newest frame. The history condition uses three ordered physical observations. The 80 start comparison shares stock rollouts with the primary test.</p><table><tr><th>Readout</th><th>Goals / 80</th></tr>')
    for a,c in notes['cameras']['all']['arms'].items():
        parts.append(f'<tr><td>{e(NAMES[a])}</td><td>{c["goals"]} / 80</td></tr>')
    parts.append('</table>')
    source=ROOT/'camera_source_scores.json'
    if source.is_file():
        s=json.loads(source.read_text())
        parts.append('<h2>Expert action prediction</h2><p>Three independently trained readouts per condition, 864 fitting windows and 132 source validation windows. Each mean below weights all 12 held short instructions equally and averages the three seeds within each instruction.</p><table><tr><th>Readout</th><th>Arm MAE</th><th>Wrong gripper sign</th></tr>')
        for arm,v in [('stock',s['stock']),*s['held'].items()]:
            name=NAMES.get(arm,NAMES.get('camera_'+arm,arm))
            parts.append(f'<tr><td>{e(name)}</td><td>{v["arm_mae"]:.6f}</td><td>{100*v["fraction_wrong_gripper"]:.2f}%</td></tr>')
        parts.append('</table><p>On the same 660 held windows, the INERTIA-minus-DINO history difference was +0.000008 arm MAE, with an instruction-clustered 95% interval from −0.000018 to +0.000033. Both history readouts made the same fraction of gripper sign errors.</p>')
    parts.append('<p>Two further training seeds were each tested at one independently chosen layout per instruction. Their 40 starts are shared across seeds.</p><table><tr><th>Condition</th><th>Goals / 40</th></tr>')
    for a,c in notes['seeds']['all']['arms'].items():
        parts.append(f'<tr><td>{e(NAMES.get(a,a))}</td><td>{c["goals"]} / 40</td></tr>')
    parts.append('</table><p>The complete task-level outcomes, paired intervals and model cost measurements are in <a href="scores.json">scores.json</a>. Each camera replay comes from the corresponding native episode archive.</p></main></html>')
    (ROOT/'index.html').write_text('\n'.join(parts))

if __name__=='__main__':
    main()
