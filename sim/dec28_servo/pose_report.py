"""Report the fresh physically supervised camera-controller panel with real trace examples."""
from pathlib import Path
import json,sys
import numpy as np
from PIL import Image
from protocol import FAMILIES,sha,save
from report import jaw,clustered
from motion_pose import pixels,flow_vector
from viewer import table


ARMS=('raw_metric','raw_direct','pose_servo','motion_servo','hold','oracle')


def main(root):
    spec=json.loads((root/'protocol.json').read_text());rs=[];receipts=[];vis=root/'examples';vis.mkdir(exist_ok=True)
    with np.load(root/'motion.npz') as f:coef=f['coef'];sd=f['sd']
    for case in spec['cases']:
        file=root/'native'/(case['key']+'.npz')
        with np.load(file) as f:
            q=f['q'];t=f['goal_q'];rgb=f['rgb'];target=f['goal_rgb'];o=ARMS.index('oracle');q0=f['q0'];assert np.array_equal(q[:,o],t) and np.array_equal(rgb[:,o],target) and np.array_equal(f['end_receipts'][:,o],f['goal_end_receipts'])
            receipts.append(dict(case=case['key'],sha=sha(file),shared=f['shared_prefix_checks'].tolist(),initial=f['start_receipt'].tolist()))
            goal96=np.stack([pixels(im) for im in target[:,-1]]);s96=np.stack([pixels(f['start'])]*5);pred=(flow_vector(s96,goal96)/sd)@coef
            for i,g in enumerate(FAMILIES):
                tr=t[i,-1];true_delta=np.r_[(tr[:3]-q0[:3])*1000,(jaw(tr)-jaw(q0))*1000];err=pred[i]-true_delta;arms={}
                for a,key in enumerate(ARMS):
                    end=q[i,a,-1];ep=np.linalg.norm(end[:3]-tr[:3])*1000;ej=abs(jaw(end)-jaw(tr))*1000
                    arms[key]=dict(ee_mm=float(ep),jaw_mm=float(ej),hit=int(ep<=5 and ej<=5),tight=int(ep<=3 and ej<=3),loose=int(ep<=8 and ej<=8),rgb_mae=float(np.abs(rgb[i,a,-1].astype('i2')-target[i,-1].astype('i2')).mean()))
                rs.append(dict(case=case['key'],suite=case['suite'],task=case['task'],init=case['init'],goal=g,arms=arms,nontrivial=bool(np.linalg.norm(true_delta[:3])>5 or abs(true_delta[3])>5),optical_decoding_ee_mm=float(np.linalg.norm(err[:3])),optical_decoding_jaw_mm=float(abs(err[3]))))
                img=np.vstack([np.hstack(rgb[i,ARMS.index(a)]) for a in ['raw_metric','pose_servo','motion_servo','oracle']]);Image.fromarray(img).resize((740,592),Image.Resampling.LANCZOS).save(vis/(case['key']+'_'+g+'.jpg'),quality=84)
    stats={};pairs={}
    for k,rows in [('all',rs),('nontrivial',[r for r in rs if r['nontrivial']]),('libero90',[r for r in rs if r['suite']=='90']),('libero10',[r for r in rs if r['suite']=='10'])]:
        stats[k]={a:{met:clustered([r['arms'][a][met] for r in rows],rows) for met in ['ee_mm','jaw_mm','hit','tight','loose','rgb_mae']} for a in ARMS}
        pairs[k]={f'{a}_minus_{b}':{m:clustered([r['arms'][a][m]-r['arms'][b][m] for r in rows],rows) for m in ['hit','ee_mm','jaw_mm']} for a,b in [('pose_servo','raw_metric'),('motion_servo','pose_servo'),('motion_servo','raw_metric'),('motion_servo','raw_direct')]}
    cam={k:clustered([r[k] for r in rs],rs) for k in ['optical_decoding_ee_mm','optical_decoding_jaw_mm']};save(root/'scores.json',dict(rows=len(rs),native=len(rs)*len(ARMS),references=len(rs),arms=stats,paired=pairs,optical_actual_target_changes=cam,receipts=receipts));save(root/'physical_rows.json',rs)
    m=json.loads((root/'motion_fit.json').read_text());d=json.loads((root/'fit.json').read_text());best=min(d['source_validation'].values(),key=lambda a:a['mean_square']);opt=m['validation'][str(m['selected'])];s=stats['all'];N=len(rs);sort=lambda r:(r['case'],r['goal']);ab=sorted(rs,key=sort);example=next((r for r in ab if r['arms']['motion_servo']['hit']!=r['arms']['pose_servo']['hit']),ab[0])
    h='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Can the camera recover physical coordinates?</title><style>body{max-width:960px;padding:2rem 1rem;margin:auto;background:#faf9f5;color:#233b3d;font:16px/1.55 system-ui}h1{font:600 clamp(2.1rem,5vw,3.5rem)/1.05 Georgia,serif}table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #c7d0cb;padding:.45rem;text-align:left}img{max-width:100%;height:auto}a{color:#176469}.overflow{overflow:auto}</style><main><h1>Can physical supervision turn an image difference into a better command?</h1>'''
    h+=f'<p>Both positive controls were allowed to see measured hand and jaw changes on source simulations. At execution, each received only a live image, a goal image, its own last command and the remaining control budget. Sixteen fresh task/initialization pairs yielded {N} reachable goals. This panel reused the adaptive study’s source-command prefixes at the new physical initialization 22. Every policy had four decisions and sixteen controls.</p>'
    h+=table(['Camera/controller','Hits / '+str(N),'Mean hand error (mm)','Mean jaw error (mm)'],[[a,int(s[a]['hit']['sum']),f'{s[a]["ee_mm"]["mean"]:.1f}',f'{s[a]["jaw_mm"]["mean"]:.1f}'] for a in ARMS]);h+='<h2>Two ways to estimate displacement</h2>'
    h+=f'<p>The DINO coordinate readout was fit on 240 source starts. Source validation on 60 other starts selected a linear ridge mapping over a nonlinear candidate. Its mean predicted-displacement error was {best["ee_mm"]:.1f} mm for the hand and {best["jaw_mm"]:.1f} mm for the jaw. The optical readout solves local image-derivative equations and then learns the mapping to physical displacement. Its corresponding errors were {opt["ee_mm"]:.1f} and {opt["jaw_mm"]:.1f} mm. Both use identical source-fitted command effects, a camera-only current-jaw estimate and identical search at execution.</p>'
    h+=f'<p>On the new native target pictures the actual optical displacement-decoding error was {cam["optical_decoding_ee_mm"]["mean"]:.1f} mm hand and {cam["optical_decoding_jaw_mm"]["mean"]:.1f} mm jaw at decision zero. Native controller success further requires executing the proposed motion. Action-only metric and direct-inverse baselines never used the privileged physical labels during fitting.</p>'
    h+=f'<figure><img src="examples/{example["case"]}_{example["goal"]}.jpg"><figcaption>Columns show 0, 4, 8, 12 and 16 applied controls. Rows are raw calibrated, physically supervised DINO, optical differential and demonstrated reference. The final reference image is the target. The example is the first native-key disagreement between the two source-supervised controls, or the first case if they always agree.</figcaption></figure>'
    h+='<p><a href="scores.json">Paired native evidence and task-cluster intervals</a> · <a href="protocol.json">Frozen source-label and native study</a> · <a href="../index.html">Original camera-goal study</a></p></main></html>'; (root/'index.html').write_text(h)


if __name__=='__main__':main(Path(sys.argv[1]))
