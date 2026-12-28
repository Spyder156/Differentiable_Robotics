"""Assemble the research reader and a standalone figure from archived RunPod results."""
import argparse,csv,gzip,json
from pathlib import Path
import numpy as np
from PIL import Image
from core import write,sha

def packet(root):
    paths={'unseen':root/'main_summary.json','familiar':root/'familiar/main_summary.json','pixels':root/'pixel_summary.json'}
    s={k:json.loads(p.read_text()) for k,p in paths.items()};films=json.loads((root/'films/index.json').read_text());lock=json.loads((root/'fit_lock.json').read_text())
    by={r['file']:{} for r in films}
    for p in sorted((root/'test_pixel').glob('*.json')):
        f=json.loads(p.read_text())
        for c in ('clean','jitter'):
            for r in f[c]['by_episode']:
                k=f"{r['id']}_{r['start']}";by[k][p.stem+'/'+c]=dict(d=r['detections'],e=round(r['scaled_arm_error'],4),p=r['pred'],t=r['tp'])
    for r in films:r['outputs']=by[r['file']]
    tasks=json.loads((root.parent/'dec28_policy/data/tasks.json').read_text())
    return s,films,lock,tasks

def figure(root,s,films):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    f=plt.figure(figsize=(13,7.7),layout='constrained');g=f.add_gridspec(2,4,height_ratios=[1.5,1])
    colors=['#617c83','#e39c55','#197468','#aa6378']
    for j,metric in enumerate(('f1','arm_error')):
        a=f.add_subplot(g[0,2*j:2*j+2]);names=['raw','best_slow','innovation','state'];x=np.arange(2)
        for n,(m,col) in enumerate(zip(names,colors)):
            y=[s[p]['table']['proprio']['clean'][m][metric]['mean'] for p in ('familiar','unseen')]
            a.bar(x+(n-1.5)*.19,y,width=.18,color=col,label={'raw':'Raw','best_slow':'Selected EMA','innovation':'Slow + innovation','state':'Measured state only'}[m])
        a.set_xticks(x,['New episode / familiar instruction','New instruction']);a.set_ylabel('Directional event F1' if metric=='f1' else 'Normalized arm-command MAE');a.set_title('Predicting gripper transitions' if metric=='f1' else 'Predicting the six arm controls');a.spines[['top','right']].set_visible(False)
        if j==0:a.legend(frameon=False,fontsize=8)
    r=next(v for v in films if v['switch']);ind=r['switch'][0][0]+4;sheet=Image.open(root/'films'/(r['file']+'.webp')).convert('RGB')
    for j,(idx,condition,label) in enumerate(((max(0,ind-4),0,'Four controls earlier'),(ind,0,'At command transition'),(ind,1,'Same frame, one-pixel shift'),(min(27,ind+4),0,'Four controls later'))):
        x=(idx%7)*120;y=(idx//7+4*condition)*120;ax=f.add_subplot(g[1,j]);ax.imshow(sheet.crop((x,y,x+120,y+120)));ax.axis('off');ax.set_title(label,fontsize=10)
    f.suptitle('Does an immediate visual innovation improve action and gripper timing?',fontsize=18)
    f.supxlabel('Point estimates average three seeds and weight each instruction equally.  ·  All visual controllers include measured state in these panels.\nCamera example is the first archived optical window containing a labeled command switch, selected independently of predictions.',fontsize=9)
    f.savefig(root/'continuity_events.pdf',bbox_inches='tight');f.savefig(root/'continuity_events.png',dpi=145,bbox_inches='tight');plt.close(f)

def main(root):
    studies,films,lock,tasks=packet(root);figure(root,studies,films)
    summary={k:dict(table=v['table'],comparisons={m:{name:{metric:val[metric] for metric in ('f1','arm_error')} for name,val in mg.items()} for m,mg in v['contrasts'].items()}) for k,v in studies.items()}
    chosen=next(i for i,v in enumerate(films) if v['switch'])
    payload=dict(studies=summary,films=films,defaults=lock['best_slow'],tasks=tasks,chosen=chosen)
    index=Path(__file__).with_name('viewer.html').read_text().replace('__DATA__',json.dumps(payload,separators=(',',':')).replace('</','<\\/'))
    (root/'index.html').write_text(index)
    def delta(co,mo,k,field):
        x=studies[co]['contrasts'][mo][k][field];l,h=x['ci95'];return f"{x['mean']:+.4f} [{l:+.4f}, {h:+.4f}]"
    lines=['# Smoothing, current visual innovation and robot controls','','In ten held-out instructions, training with a slow visual state plus its instantaneous residual lowered continuous arm-action error. Masking the residual in that same fitted model changed little. The arm improvement is associated with training the representation this way. We found no corresponding improvement in the ability to time a gripper switch.','',
        'The frozen original INERTIA v1c encoder supplies 17 source-projected camera tokens (544 coordinates per frame). Each identically sized readout fuses two visual streams and passes the result to a causal GRU. Every model knows the instruction. The proprioceptive panel additionally observes measured end-effector pose and finger positions. The state-only control sees those measurements and the instruction. No model receives a previous or future expert command, a contact indicator or a transition annotation during inference.','',
        '| Evaluation | Input | Readout | Directional event F1 | Arm MAE |','|---|---|---|---:|---:|']
    for key,desc in [('familiar','New demos / familiar tasks'),('unseen','New instructions'),('pixels','Re-encoded clean windows')]:
        for mo in ('vision','proprio'):
            for m in (['raw','best_slow','dual','innovation']+(['state'] if mo=='proprio' else [])):
                v=studies[key]['table'][mo]['clean'][m];lines.append(f"| {desc} | {mo} | {m} | {v['f1']['mean']:.3f} | {v['arm_error']['mean']:.3f} |")
    lines+=['','## What transfers','',
        'The main split uses 1,183 source training episodes, 131 separate validation episodes and 379 held-out episodes. All three seeds use the same 30 source instruction IDs. Each original transfer test covers ten different instructions and 1,305 actual signed gripper-command switches. The secondary familiar-task fold excludes five complete episodes per source instruction from its newly initialized policies and normalization, leaving 1,033 training episodes and 150 held-out familiar episodes. Earlier experiments and the frozen source projection had access to those archive episodes. This follow-up was registered after seeing the transfer event floor.','',
        'Paired estimates resample the ten or thirty distinct instruction IDs, retaining the same episodes and all seeds for each method. Confidence intervals describe those tasks. An event detection must match the expert switch direction within two controls. The inference rule is causal, with a global threshold calibrated on source validation and four controls between alerts. Arm MAE is averaged over six source-standardized continuous coordinates. Command switches measure demonstrations and do not certify physical contact.','']
    for key,label in [('unseen','New instructions'),('familiar','New episodes on familiar instructions')]:
        for mo in ('vision','proprio'):
            lines.append(f"- {label}, {mo}: innovation minus source-selected single EMA gives arm MAE {delta(key,mo,'clean__innovation__minus__best_slow','arm_error')} and event F1 {delta(key,mo,'clean__innovation__minus__best_slow','f1')}.")
        lines.append('')
    for mo in ('vision','proprio'):
        lines+= [f"- {mo}: clean minus zeroed residual, with the trained weights fixed, changes unseen arm MAE by {delta('unseen',mo,'innovation__clean__minus__mask','arm_error')}. A two-tick camera delay changes innovation arm MAE by {delta('unseen',mo,'innovation__lag2__minus__clean','arm_error')}. The real one-pixel camera intervention changes it by {delta('pixels',mo,'innovation__jitter__minus__clean','arm_error')}.", '']
    v=studies['unseen']['table']['vision']['clean']['innovation'];ret=studies['familiar']['table']['vision']['clean']['innovation'];c=v['counts_by_seed']
    lines+=[f"The camera-only innovation policy produced {', '.join(str(x['pred']) for x in c)} alerts across the three held-out seed runs and correctly matched {', '.join(str(x['tp']) for x in c)} out of {c[0]['events']} true switches per run. Its threshold-free exact-tick directional average precision was {v['AP_exact']['mean']:.3f}, versus {v['AP_exact_prevalence']['mean']:.3f} event prevalence. On removed familiar episodes these were {ret['AP_exact']['mean']:.3f} and {ret['AP_exact_prevalence']['mean']:.3f}. The problem includes weak transfer of the underlying score ranking.",'',
        'The optical comparison uses 180 held-out contiguous windows drawn from six episodes per instruction, with 72 genuine switches in the 24 scored controls per window. We separately re-encoded 5,040 matched clean and translated frames from original RGB. Each one-pixel translation uses border replication. The exact preceding clean prefix initializes the recurrent model and causal trigger. Small effects under this intervention and under a two-control delay do not demonstrate full visual robustness. These are demonstration readouts; robot task-completion scores were outside this study.','',
        '[Interactive camera and decision timelines](index.html) · [Standalone paper figure](continuity_events.pdf) · [Paired new-instruction results](main_summary.json) · [Familiar-task follow-up](familiar/main_summary.json) · [Optical intervention](pixel_summary.json) · [Exact per-episode scores](episode_scores.csv.gz)']
    optical=json.loads((root/'pixel_pairs/lock.json').read_text())['tasks']
    lines+=['',f"Re-encoding the clean stored RGB achieved a minimum cosine of {min(v['min_2304_source_cos'] for v in optical):.6f} against its archived 2,304-coordinate camera output. After projection, the largest per-window relative difference from the archived 544-coordinate trajectory was {100*max(v['largest_projected_relative_error'] for v in optical):.2f}%. The optical comparison pairs the re-encoded clean image with its re-encoded shifted counterpart; the full-episode comparison uses the archive camera features throughout."]
    (root/'FINDINGS.md').write_text('\n'.join(lines)+'\n')
    with gzip.open(root/'episode_scores.csv.gz','wt',newline='') as stream:
        cols=['study','model','condition','id','start','task','n','tp','pred','events','match_abs_error','match_signed_error','scaled_arm_error','native_arm_error','gripper_accuracy','gain_at_event','gain_else'];writer=csv.DictWriter(stream,cols,extrasaction='ignore');writer.writeheader();entries=0
        for label,direc in [('unseen',root/'test_main'),('familiar',root/'familiar/test_main'),('pixels',root/'test_pixel')]:
            for fn in sorted(direc.glob('*.json')):
                for c,body in json.loads(fn.read_text()).items():
                    for r in body['by_episode']:writer.writerow(dict(**r,study=label,model=fn.stem,condition=c));entries+=1
    write(root/'publication.json',dict(page=sha(root/'index.html'),figure=sha(root/'continuity_events.pdf'),tables=sha(root/'episode_scores.csv.gz'),rows=entries,models=78,paired_windows=len(films),first_visual_case=films[chosen]['file']))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);main(p.parse_args().root)
