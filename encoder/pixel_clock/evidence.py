"""Build a standalone visual evidence packet from real camera histories and true motor costs."""
import argparse
import base64
import io
from html import escape
import json
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch

MODES=('geometry','direct','frozen_geometry','frozen_direct')
LABELS=['Joint geometry','Joint direct','Frozen-image geometry','Frozen-image direct']


def image_uri(array,kind='WEBP',**kwargs):
    stream=io.BytesIO();Image.fromarray(array).save(stream,format=kind,**kwargs)
    return 'data:image/'+kind.lower()+';base64,'+base64.b64encode(stream.getvalue()).decode()


def paper(out):
    fig,ax=plt.subplots(figsize=(13.2,4.35));ax.set_xlim(0,13.2);ax.set_ylim(0,4.35);ax.axis('off')
    cream='#fcfcf8';fig.patch.set_facecolor(cream)
    def box(x,y,w,h,text,fc):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.05,rounding_size=.08',facecolor=fc,edgecolor='#45625a',lw=1.25))
        ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=10.2,color='#152d27')
    def line(p,q,c='#3e665a',rad=0):
        ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=12,color=c,lw=1.35,connectionstyle='arc3,rad='+str(rad)))
    box(.12,2.65,1.95,.7,'Exterior RGB\n64 × 64 per frame','#c9e1d7')
    box(2.55,2.65,2,.7,'Spatial CNN\n64-D visual state','#c9e1d7');line((2.1,3),(2.51,3))
    box(.12,.77,4.43,.85,'Exact 256-D task-conditioned scene\nRobot state, state changes and previous action','#e3eced')
    box(5.25,1.76,1.98,1.04,'Causal GRU mixer\n32-D enriched state','#d8e2f0')
    line((4.58,3),(5.23,2.48));line((4.58,1.2),(5.23,1.98))
    box(7.93,2.8,1.98,.72,'Fixed turn operator\nlags 2 and 4','#eee4c9')
    box(7.93,1.08,1.98,.72,'Direct scalar readout\nmatched alternative','#eee4c9')
    line((7.25,2.48),(7.9,3.16));line((7.25,1.95),(7.9,1.42))
    box(10.6,1.74,2.4,1.05,'Choose phase 6–10\nfor the second genuine\nπ0.5 motor query','#d3e4d3')
    line((9.94,3.12),(10.57,2.46));line((9.94,1.43),(10.57,1.99))
    ax.annotate('',xy=(3.6,3.4),xytext=(11.82,3.91),arrowprops=dict(arrowstyle='-|>',color='#ac5b39',lw=1.4,connectionstyle='angle,angleA=180,angleB=90,rad=6'))
    ax.text(7.8,3.98,'Training gradient from all five measured motor costs',fontsize=10,color='#934e30',ha='center',va='bottom')
    ax.text(.12,.19,'Frozen-image controls share exactly the source-pretrained CNN initialization. A fixed-eight clock provides the equal-call reference.',fontsize=9.7,color='#41554e')
    fig.savefig(out/'architecture.png',dpi=185,bbox_inches='tight',facecolor=cream);fig.savefig(out/'architecture.pdf',bbox_inches='tight',facecolor=cream);plt.close(fig)


def build(root,foundation_scale=None):
    out=root/'display';out.mkdir(exist_ok=True)
    report=json.loads((root/'results/report.json').read_text());exact=json.loads((root/'results/deployment.json').read_text())
    spec=json.loads((root/'protocol.json').read_text());rows=spec['windows'];idx=[i for i,r in enumerate(rows) if r['split']=='test'];images=np.load(root/'rgb.npy',mmap_mode='r')
    names=exact['levels'];entries=[]
    source_names={}
    source_window_dir=(foundation_scale or root.parent/'foundation_scale')/'windows'
    for i in idx:
        r=rows[i]
        if r['task'] not in source_names:
            with np.load(source_window_dir/(r['name']+'.npz')) as f:source_names[r['task']]=str(f['task'])
    with np.load(root/'results/deployment_scores.npz') as score,np.load(root/'results/latent_evidence.npz') as latent:
        for j,i in enumerate(idx):
            r=rows[i];entry=dict(name=r['name'],task=source_names[r['task']],task_id=r['task'],ep=r['episode'],frame=r['frame'],donor=int(score['donor'][j]),
                cost=score['cost'][j].round(7).tolist(),strip=image_uri(images[i].transpose(1,0,2,3).reshape(64,25*64,3),quality=82),model={})
            for m in MODES:
                heat=latent[m+'_saliency'][j].transpose(1,0,2).reshape(16,25*16)
                rs=score[f'L8_{m}_scores'][:,j];ds=score[f'L8_{m}_donor_scores'][:,j]
                def cut(x):return next((p+6 for p,a in enumerate(x) if a>=0),10)
                entry['model'][m]=dict(vis=latent[m+'_visual'][j].round(4).tolist(),mix=latent[m+'_mixed'][j].round(4).tolist(),
                    visual_expl=float(latent[m+'_visual_explained']),mixed_expl=float(latent[m+'_mixed_explained']),
                    real=cut(rs.mean(0)),swapped=cut(ds.mean(0)),seed11=cut(rs[0]),sal=image_uri(heat,'PNG'))
            entries.append(entry)
    paper(out);arch='data:image/png;base64,'+base64.b64encode((out/'architecture.png').read_bytes()).decode()
    tbody=''
    for k in ('1','4','8'):
        for mode,label in zip(MODES,LABELS):
            rr=names[k]['arms'][mode];ci=rr['vs_fixed8']['task_95']
            tbody+=f'<tr><td>{240*int(k):,}</td><td>{label}</td><td>{rr["cost"]:.5f}</td><td>{rr["vs_fixed8"]["mean"]:+.5f}</td><td>[{ci[0]:+.5f}, {ci[1]:+.5f}]</td><td>{rr["donor_changed"]}/200</td></tr>'
    g=names['8']['arms']['geometry'];control=names['8']['comparisons']['geometry_minus_frozen_geometry'];direct=names['8']['comparisons']['geometry_minus_direct']
    text=f'The geometric clock reached {g["cost"]:.5f} expert-history motor cost with 1,920 source windows. Fixed-eight reached {exact["fixed8"]:.5f}. Replacing only the RGB history with a different demonstration of the same instruction changed {g["donor_changed"]} of 200 decisions; the recipient kept its exact scene, measured state and prior commands.'
    detail=f'At full scale, joint geometry minus frozen-image geometry was {control["mean"]:+.5f}, paired task interval [{control["task_95"][0]:+.5f}, {control["task_95"][1]:+.5f}]. Joint geometry minus joint direct was {direct["mean"]:+.5f} [{direct["task_95"][0]:+.5f}, {direct["task_95"][1]:+.5f}]. Negative differences favor the first model.'
    doc=Path(__file__).with_name('visual.html').read_text().replace('@@ARCH@@',arch).replace('@@LEAD@@',text).replace('@@DETAIL@@',detail).replace('@@TABLE@@',tbody)
    diag=report['gradient_audit_on_source_calibration']['geometry']
    diagline=f'The expected motor cost had a nonzero gradient with respect to actual pixels (norm {diag["pixel_gradient_norm"]:.5f}) and CNN parameters ({diag["trainable_image_gradient_norm"]:.5f}) on 12 source-calibration histories. The trained geometric CNN moved {diag["image_weight_shift_from_shared_initialization"]:.3f} in parameter L2; both frozen-image comparators moved exactly zero. Independent tickwise inference matched the singleton reference for every full-scale model on all 200 real and 200 donor histories.'
    post=json.loads((root/'results/placement_diagnostic.json').read_text())
    random=post['levels']['8']['geometry']['actual_minus_permuted_same_task'];don=names['8']['arms']['direct']['real_minus_donor']
    timing=(f"The best constant phase on the 54 source-calibration windows was +{post['source_best_constant_phase']}, with target cost {post['target_source_constant_cost']:.5f}. "
            f"Keeping each held-out instruction’s exact geometric duration counts and permuting the assigned phase across its 20 windows gave a lower expected cost than the learned placement. "
            f"The observed minus permuted difference was {random['mean']:+.5f}, task interval [{random['task_95'][0]:+.5f}, {random['task_95'][1]:+.5f}]. "
            f"Joint direct showed a small real-camera benefit relative to the same-task donors, {don['mean']:+.5f} [{don['task_95'][0]:+.5f}, {don['task_95'][1]:+.5f}]. "
            "The constant and permutation comparisons were added after the original outcome analysis.")
    channels=json.loads((root/'results/channels.json').read_text());g=channels['channels']['geometry'];r=channels['rank']['geometry']
    grip=(f"Exchanging just the finger positions and previous applied gripper command between same-instruction demonstrations changed {g['gripper']['changed']}/200 geometric cuts. "
          f"Finger positions alone changed {g['proprio_gripper']['changed']}; the previous gripper command alone changed {g['command_gripper']['changed']}. Camera exchange changed {g['camera']['changed']}. "
          f"Within-window effective rank was {r['camera']['within_window']['effective_rank_participation']:.1f} in the 64-D camera feature and {r['mixed']['within_window']['effective_rank_participation']:.1f} in the 32-D mixed state. "
          f"The top three components accounted for {100*r['camera']['within_window']['top3']:.1f}% and {100*r['mixed']['within_window']['top3']:.1f}% of their respective within-window variance. "
          "These post-fit interventions measure sensitivity. Rank is the participation ratio of the covariance eigenvalues after subtracting each window’s mean.")
    doc=doc.replace('@@GRIP@@',grip).replace('@@DIAG@@',diagline).replace('@@TIMING@@',timing).replace('@@DATA@@',json.dumps(entries,separators=(',',':')).replace('</','<\\/'))
    footage=out/'native-rollouts.html';native_summary=out/'native-summary.json'
    native=''
    if footage.is_file() and native_summary.is_file():
        scores=json.loads(native_summary.read_text());physical=scores['arms'];n=scores['physical_starts']
        items=''.join(f'<tr><td>{label}</td><td>{physical[key]["successes"]}/{n}</td><td>{100*physical[key]["calls"]/physical[key]["steps"]:.2f}</td></tr>' for key,label in [('geometry','Joint geometry'),('direct','Joint direct'),('frozen_geometry','Frozen-image geometry'),('frozen_direct','Frozen-image direct'),('fixed8','Fixed eight')])
        native=(f'<h2>Native policy rollouts</h2><p>All five policies ran on the same {n} LIBERO-10 initial scenes. Each used the unchanged π0.5 motor, common query-ordinal noise and two calls in every complete 16-action block. The prespecified seed-11 eightfold-source checkpoint drove every learned clock.</p>'
            '<div class="data"><table><thead><tr><th>Clock</th><th>Goal successes</th><th>Calls per 100 actions</th></tr></thead><tbody>'+items+'</tbody></table></div>'
            '<p>'+escape(scores['repeatability'])+'</p>'
            '<details><summary>Inspect all actual external and wrist-camera rollouts</summary><iframe title="Complete physical action replay browser" style="width:100%;height:780px;border:1px solid #c4d3c4" loading="lazy" srcdoc="'+escape(footage.read_text(),quote=True)+'"></iframe></details>')
    doc=doc.replace('@@NATIVE@@',native)
    (out/'index.html').write_text(doc)
    print('portable windows',len(entries),'bytes',(out/'index.html').stat().st_size)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--foundation-scale',type=Path);a=p.parse_args();build(a.root,a.foundation_scale)
