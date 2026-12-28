"""Summarize frozen motor use of dynamic vision and measured fingers."""
import json
import numpy as np

def use_section(root,modes,names):
    docs={(m,s):json.loads((root/'use'/(f'{m}_{s}.json')).read_text())['results'] for m in modes for s in (11,22,33)}
    results={};cohorts=('familiar','withheld')
    for m in modes:
        results[m]={}
        for p in cohorts:
            cols=results[m][p]={}
            for alt in ('first','delay','mean','finger_mean'):
                tab=cols[alt]={}
                for k in ('mae','F1','grip_accuracy'):
                    rows=[]
                    for s in (11,22,33):
                        x=docs[m,s][p][alt]['task'];y=docs[m,s][p]['true']['task'];nameset=sorted(x,key=int)
                        rows.append([x[t][k]-y[t][k] for t in nameset if x[t][k] is not None])
                    groups=np.mean(rows,0);rng=np.random.default_rng(9196)
                    boot=groups[rng.integers(len(groups),size=(5000,len(groups)))].mean(1)
                    tab[k]=dict(delta=float(groups.mean()),CI=np.percentile(boot,[2.5,97.5]).tolist(),seed_mean=np.mean(rows,1).tolist(),tasks=len(groups))
    (root/'camera_use.json').write_text(json.dumps(results,indent=1))
    h='<section><h2>Does the trained motor use changing images?</h2><p>At every tick, repeat the initial camera representation while preserving the robot’s actual pose, measured fingers and instruction. The motor sees the same scene but loses all later visual motion. Compare its output to the same weights on the unmodified demonstration. A separate test delays vision by one control tick; a third removes only the measured finger coordinates.</p>'
    for p,title in [('withheld','Excluded instructions'),('familiar','New demonstrations of familiar instructions')]:
        h+='<h3>'+title+'</h3><div class="scroll"><table><thead><tr><th>Camera training</th><th>First image only · MAE Δ</th><th>First image only · F1 Δ</th><th>1 tick delay · MAE Δ</th><th>1 tick delay · F1 Δ</th><th>Remove fingers · F1 Δ</th></tr></thead><tbody>'
        for m in modes:
            q=results[m][p];vals=[q[c][k]['delta'] for c,k in [('first','mae'),('first','F1'),('delay','mae'),('delay','F1'),('finger_mean','F1')]]
            h+='<tr><td>'+names[m]+'</td>'+''.join(f'<td>{v:+.3f}</td>' for v in vals)+'</tr>'
        h+='</tbody></table></div>'
    h+='<p>The displayed entries subtract clean baseline from the ablation, so positive arm error or negative F1 means the altered input hurt. Paired intervals and the all-camera-mean check are available in the evidence.</p><p><a href="camera_use.json">Per-task intervention results</a> · <a href="code/USE_PROTOCOL.md">Diagnostic registration</a></p></section>'
    return h
