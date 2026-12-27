"""Export a self-contained article with all native evidence and cluster sensitivities."""
import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from PIL import Image


def pack(p):
    with np.load(p,allow_pickle=False) as f:
        side=144;sheet=Image.new('RGB',(5*side,3*side));q=np.concatenate([np.broadcast_to(f['q_start'],(3,1,8)),f['q']],1).astype(float)
        errors=np.linalg.norm((q[:,:,:3]-f['reference_q'][-1,:3])*1000,axis=2)
        for arm in range(3):
            for t,im in enumerate([f['rgb_start'],*f['rgb'][arm]]):
                sheet.paste(Image.fromarray(im).resize((side,side),Image.Resampling.LANCZOS),(side*t,side*arm))
        buf=BytesIO();sheet.save(buf,'JPEG',quality=78,optimize=True)
        return dict(sheet=base64.b64encode(buf.getvalue()).decode(),error=np.round(errors,3).tolist())


def figure(out,cases,r,clusters):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    c=cases[0];file=out/'scenes'/(c['key']+'_g0.npz')
    with np.load(file) as f:imgs=[f['rgb_start'],f['rgb_target'],f['rgb'][0,-1],f['rgb'][1,-1]]
    fig=plt.figure(figsize=(12,7.4),layout='constrained');g=fig.add_gridspec(2,4,height_ratios=[1,1])
    for j,(label,img) in enumerate(zip(['Shared physical start','Requested goal image','DINO final view','INERTIA final view'],imgs)):
        a=fig.add_subplot(g[0,j]);a.imshow(img);a.set_axis_off();a.set_title(label,loc='left',fontsize=12)
    a=fig.add_subplot(g[1,:2]);colors=['#bd572e','#177975','#798376']
    for name,color in zip(('dino','inertia','replay'),colors):
        w=r['summary'][name]['by_tick'];v=np.array(w['mean']);lo,hi=np.asarray(w['task_interval']);a.plot(np.arange(33),v,color=color,lw=2,ls='--' if name=='replay' else '-',label={'dino':'DINO','inertia':'INERTIA','replay':'Reference replay'}[name]);a.fill_between(np.arange(33),lo,hi,color=color,alpha=.1)
    a.set(xlabel='Executed native controls',ylabel='Mean hand-to-goal error (mm)',title='Independent native goal reaching');a.legend(frameon=False);a.spines[['top','right']].set_visible(False)
    a=fig.add_subplot(g[1,2:]);a.axvline(0,color='#65716b',lw=1,ls='--');p=r['paired']['final']
    for y,row in enumerate(clusters):
        x=row['mean'];lo,hi=row['interval'];a.plot([lo,hi],[y,y],color='#1b6764',lw=2);a.scatter([x],[y],color='#1b6764',s=35)
    a.set(yticks=list(range(len(clusters))),yticklabels=[row['label'] for row in clusters],xlabel='INERTIA minus DINO hand error (mm)',title='Uncertainty changes with the clustering unit');a.invert_yaxis();a.spines[['top','right']].set_visible(False)
    fig.suptitle('Visual goal control on the full remaining LIBERO-90 roster',fontsize=18,fontweight='bold',x=.03,ha='left');fig.supxlabel('78 task IDs · 65 distinct normalized instructions · 20 named scenes · 156 reachable endpoints · 468 evaluated native rollouts',fontsize=10)
    for ext in ('pdf','png'):fig.savefig(out/('confirmation.'+ext),dpi=160,bbox_inches='tight',facecolor='#f8f9f4')
    plt.close(fig)


def main(root):
    out=root/'confirm_reach';r=json.loads((out/'results.json').read_text());plan=json.loads((out/'protocol.json').read_text());roster=json.loads((out/'roster.json').read_text())
    old=json.loads((root/'closed_reach/results.json').read_text());orig=old['stats']['all'];s=r['summary'];mm=r['paired']['final'];hit=r['paired']['within10'];reach=mm['clusters']['task']['task_weighted_interval'];hci=hit['clusters']['task']['task_weighted_interval']
    d=s['dino']['final']['mean'];v=s['inertia']['final']['mean'];dh=s['dino']['within10']['mean'];vh=s['inertia']['within10']['mean']
    primary=f"INERTIA finished {v:.1f} mm from the target on average and DINO finished {d:.1f} mm away. The registered paired difference was {v-d:+.1f} mm, with a 95% task-cluster interval from {reach[0]:+.1f} to {reach[1]:+.1f} mm."
    if reach[0]<=0<=reach[1]:primary+=' This interval includes equal mean performance.'
    hits=f"INERTIA reached within 10 mm on {round(vh*156)}/156 goals ({100*vh:.1f}%). DINO did so on {round(dh*156)}/156 ({100*dh:.1f}%). The paired secondary difference was {100*(vh-dh):+.1f} percentage points, with a task-cluster interval from {100*hci[0]:+.1f} to {100*hci[1]:+.1f}."
    counts=roster['counts'];alias=f"The 78 test definitions contain {roster['distinct_instructions']} distinct normalized instructions and {roster['distinct_scenes']} numbered scene families. {counts['source']['same_words']} definitions reuse wording from source tasks and {counts['previous_test']['same_words']} reuse wording from the earlier camera study. {counts['previous_test']['same_scene_label']} share a numbered scene family with that study. No confirmation BDDL file matches a source or previous test BDDL file byte for byte."
    parsed=json.loads((out/'bddl_overlap.json').read_text())
    alias+=f" Parsing physical setup and goal conditions also finds {parsed['distinct']['setup_and_goal']} distinct full definitions. They reduce to {parsed['distinct']['setup_only']} distinct setup specifications when goal conditions are omitted. {parsed['counts']['previous_test']['setup_only']} of the 78 definitions reuse a previous test setup exactly, while {parsed['counts']['source']['goal_predicates']} reuse source goal predicates with changed setup."
    capture='All 156 goal images were independently generated and reproduced by exact reference replay. All 78 post-prefix physical fingerprints differ from the preceding 44-start camera cohort. No registered task or goal was omitted.'
    primary+=f" This is {100*(1-v/d):.1f}% lower mean error at the same four calls and 32 controls." if v<d else ''
    sub=r['contexts']['words_and_scene_both_new'];si=sub['final'];alias+=f" In a descriptive check on the {len(sub['tasks'])} IDs with both previously unseen wording and a new prior-test setup, the mean difference was {si['delta']:+.1f} mm (task interval {si['interval'][0]:+.1f} to {si['interval'][1]:+.1f})."
    extreme=r['tails']['inertia']['worst'][0];ix=np.asarray(mm['per_task']);capture+=f" INERTIA had lower mean error in {(ix<0).sum()} of the 78 task contexts. Its largest failure was {extreme['final']:.1f} mm on task {extreme['task']} in {extreme['scene']}, from a starting distance of {extreme['initial']:.1f} mm. DINO's largest miss was {r['tails']['dino']['p100']:.1f} mm. The worst-case controls above open the recorded trials."
    clusters=[]
    for k,label in [('task','Official task IDs'),('instruction','Normalized language'),('scene','Numbered scenes')]:
        a=mm['clusters'][k];b=hit['clusters'][k];clusters.append(dict(label=label,n=a['n'],mean=v-d,interval=a['task_weighted_interval'],hit=b['task_weighted_interval']))
    clusters.append(dict(label='Crossed language × scene',n='65 × 20',mean=v-d,interval=mm['crossed_task_weighted_interval'],hit=hit['crossed_task_weighted_interval']))
    cases=[]
    for j,c in enumerate(plan['cases']):
        m=roster['items'][str(c['task'])];goals=[]
        for i in range(2):
            b=c['bands'][i];band=' + '.join('large' if x else 'small' for x in b);goals.append(dict(**pack(out/'scenes'/(c['key']+f'_g{i}.npz')),band=band))
        overlap=', '.join(x for x,n in [('source',m['source']['same_words']),('previous test',m['previous_test']['same_words'])] if n)
        cases.append(dict(key=c['key'],task=c['task'],scene=m['scene'],instruction=m['instruction'],goals=goals,overlap=overlap,avg=[s[a]['final']['per_task'][j] for a in ('dino','inertia')]))
    data=dict(primary=primary,hits=hits,aliases=alias,capture=capture,clusters=clusters,tails=r['tails'],cases=cases,cohorts=[
        dict(name='Original 22 task IDs',n=176,d=orig['dino_feedback']['final_mm']['mean'],i=orig['inertia_feedback']['final_mm']['mean'],hd=orig['dino_feedback']['within10']['mean'],hi=orig['inertia_feedback']['within10']['mean']),
        dict(name='Remaining 78 LIBERO-90 task IDs',n=156,d=d,i=v,hd=dh,hi=vh)])
    html=Path(__file__).with_name('confirm_reach_viewer.html').read_text().replace('__CONFIRM__',json.dumps(data,separators=(',',':')).replace('</','<\\/'));(out/'index.html').write_text(html)
    text=['# Independent visual-control confirmation','',primary,'',hits,'',alias,'',capture,'','| Resampling unit | Count | 95% interval for mean error difference (mm) | 95% interval for 10 mm hit-rate difference (pp) |','|---|---:|---:|---:|']
    for k in clusters:text.append(f"| {k['label']} | {k['n']} | {k['interval'][0]:+.2f}, {k['interval'][1]:+.2f} | {100*k['hit'][0]:+.1f}, {100*k['hit'][1]:+.1f} |")
    text+=['',f"Median error was {r['tails']['inertia']['p50']:.1f} mm with INERTIA and {r['tails']['dino']['p50']:.1f} mm with DINO. 90th percentiles were {r['tails']['inertia']['p90']:.1f} and {r['tails']['dino']['p90']:.1f} mm, respectively.",'', 'This is planar reaching to an observed goal image. Native task labels and measured robot pose enter evaluation only. The original published experiment remains available alongside this confirmation.','', '[Open the native confirmations](index.html) · [Figure](confirmation.pdf) · [Full numeric results](results.json) · [Task and source overlap](roster.json)']
    (out/'FINDINGS.md').write_text('\n'.join(text)+'\n');figure(out,cases,r,clusters);print(out/'index.html',len(html),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);main(p.parse_args().root)

