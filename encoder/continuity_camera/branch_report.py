"""Task-paired native readouts and nuisance responses on previously captured real simulator branches."""
import json,hashlib
from PIL import Image,ImageDraw
from pathlib import Path
import numpy as np

def physical_image(root):
    src=root.parent/'dec28_straight/precision_physical';first=json.loads((src/'protocol.json').read_text())['rows'][0]
    with np.load(src/'scenes'/(first['key']+'.npz')) as d:
        hold,close,arm=d['rgb'][:3,7];q=d['q'][:3,7];before=d['history'][-1]
    b=hashlib.sha256(f"forced-physical/{first['key']}/8".encode()).digest()[0]
    dy,dx=[(-1,0),(1,0),(0,1),(0,-1)][b%4];jitter=hold[(np.arange(224)-dy).clip(0,223)[:,None],(np.arange(224)-dx).clip(0,223)[None,:]]
    effects=[close,arm,jitter];sheet=Image.new('RGB',(900,495),'#f7f5ef');draw=ImageDraw.Draw(sheet)
    for i,(img,label) in enumerate(zip([hold,*effects],['Hold · same elapsed time','Close fingers','Positive x arm command','Hold image shifted 1 px'])):
        sheet.paste(Image.fromarray(img),(225*i,0));draw.text((225*i+4,229),label,fill='#173336')
    sheet.paste(Image.fromarray(before),(0,245));draw.text((4,473),'Identical image at branch start',fill='#173336')
    for i,img in enumerate(effects,1):
        diff=np.clip(np.abs(img.astype(int)-hold.astype(int))*8,0,255).astype('uint8');sheet.paste(Image.fromarray(diff),(225*i,245));draw.text((225*i+4,473),'Absolute difference from hold ×8',fill='#173336')
    sheet.save(root/'native-fork.jpg',quality=90)
    jaw=lambda x:(x[6]-x[7])*1000
    return f"First registered native replicate, {first['suite']} task {first['task']}, initialization {first['init']}. Eight identical commands changed jaw separation by {abs(jaw(q[1])-jaw(q[0])):.1f} mm in the close branch and translated the hand {np.linalg.norm(q[2,:3]-q[0,:3])*1000:.1f} mm in the arm branch, each compared with holding for the same duration."

def section(root,modes,names):
    complete=json.loads((root/'physical/complete.json').read_text());data={}
    for m in modes:
        for s in (11,22,33):
            p=root/'physical'/f'{m}_{s}_test.json'
            if p.exists():data[m,s]=json.loads(p.read_text())['rows']
    keys=['action_accuracy','eef_mm','jaw_mm','arm_rms','jaw_rms','optical','arm_ratio','jaw_ratio','native_optical','native_arm','native_jaw','effect_arm_mm','effect_jaw_mm']
    grouped={}
    for (m,s),rows in data.items():
        for cohort,select in [('all',lambda r:True),('familiar',lambda r:r['suite']!='10'),('withheld',lambda r:r['suite']=='10')]:
            for horizon in (4,8):
                for view in ('clean','shift'):
                    cells={}
                    for r in rows:
                        if r['horizon']!=horizon or r['view']!=view or not select(r):continue
                        cells.setdefault(f"{r['suite']}/{r['task']}",[]).append(r)
                    grouped[m,s,cohort,horizon,view]={t:{k:float(np.mean([r[k] for r in rr])) for k in keys} for t,rr in cells.items()}
    def vec(m,c,hr,v,k):
        return np.mean([[r[k] for _,r in sorted(grouped[m,s,c,hr,v].items())] for s in (11,22,33)],axis=0)
    summary={m:{c:{str(t):{v:{k:float(vec(m,c,t,v,k).mean()) for k in keys} for v in ('clean','shift')} for t in (4,8)} for c in ('all','familiar','withheld')} for m in modes}
    comparisons=[('augment','frozen'),('selective','augment'),('uniform','augment'),('selective','uniform')]
    if 'uniform3' in modes:comparisons+= [('uniform3','uniform'),('selective3','selective')]
    if 'signal_optical' in modes:comparisons+= [('signal','augment'),('signal_optical','selective'),('signal_optical','signal')]
    con={}
    for a,b in comparisons:
        con[a+'-'+b]={}
        for c in ('all','familiar','withheld'):
            cc=con[a+'-'+b][c]={}
            for t in (4,8):
                for v in ('clean','shift'):
                    out=cc[str(t)+v]={}
                    for k in keys:
                        pa=vec(a,c,t,v,k)-vec(b,c,t,v,k);rng=np.random.default_rng(8856)
                        boot=pa[rng.integers(len(pa),size=(5000,len(pa)))].mean(1)
                        out[k]=dict(delta=float(pa.mean()),CI=np.percentile(boot,[2.5,97.5]).tolist(),tasks=len(pa))
    (root/'physical_summary.json').write_text(json.dumps(dict(means=summary,contrasts=con),indent=1))
    def fm(x):return f'{x:.3f}'
    def ci(p):return f"{p['delta']:+.3f} [{p['CI'][0]:+.3f}, {p['CI'][1]:+.3f}]"
    section='<section><h2>Does the camera retain an actual physical movement?</h2><p>Each native LIBERO start supplied seven recorded, eight-command branches from identical physical state. The robot held still, closed its fingers, or moved in one of five arm directions. We measured the exterior image and simulated arm and jaw at controls four and eight. These are previously collected physical branches. The camera-training objectives had never been optimized on them.</p><p>An independent vision-only linear inverse model learns from 240 source starts. It sees the original image and the reached image. It predicts which command was executed and how far the hand and jaw moved. Source validation on 60 other starts chooses its ridge coefficient. None of the 40 test starts supplies motor labels for fitting. The 40 starts encompass 20 instructions with two initializations each, including five instructions from the excluded long-horizon suite.</p>'
    caption=physical_image(root);section+='<figure><img src="native-fork.jpg" alt="Identical start, native hold, jaw and positive-arm trajectories, optical control and amplified RGB differences"><figcaption>'+caption+'</figcaption></figure>'
    for cohort,title in [('all','All 40 native starts'),('withheld','Ten starts on five excluded instructions')]:
        section+=f'<h3>{title} after eight controls</h3><div class="scroll"><table><thead><tr><th>Camera objective</th><th>Clean command accuracy ↑</th><th>Shifted accuracy ↑</th><th>XYZ error (mm) ↓</th><th>Jaw error (mm) ↓</th><th>Arm / 1 px ↑</th><th>Jaw / 1 px ↑</th></tr></thead><tbody>'
        for m in modes:
            a=summary[m][cohort]['8'];section+='<tr><td>'+names[m]+'</td>'+''.join('<td>'+fm(x)+'</td>' for x in [a['clean']['action_accuracy'],a['shift']['action_accuracy'],a['clean']['eef_mm'],a['clean']['jaw_mm'],a['clean']['arm_ratio'],a['clean']['jaw_ratio']])+'</tr>'
        section+='</tbody></table></div>'
    line=con['selective-augment']['all']['8clean'];section+=f'<p>On all 20 instructions, same-time consistency versus augmented action training changed inverse motor-choice accuracy by {ci(line["action_accuracy"])} and physical-to-optical jaw response by {ci(line["jaw_ratio"])}. Each interval resamples instructions; its seeds and both starting conditions stay paired.</p>'
    qq=summary['frozen']['all']['8']['clean'];section+=f'<p>Across these exact recorded states, the mean eight-tick physical arm effect was {qq["effect_arm_mm"]:.2f} mm and the mean jaw effect was {qq["effect_jaw_mm"]:.2f} mm, both relative to holding for the same duration. The contrasts above divide camera-space distances by the response to one pixel at the identical physical time. This analysis uses the held image only for measuring effect size. The independent inverse model receives a single observed start and endpoint.</p><p><a href="physical_summary.json">Four- and eight-control results and all paired intervals</a> · <a href="code/BRANCH_PROTOCOL.md">Native assay registration</a></p></section>'
    return section
