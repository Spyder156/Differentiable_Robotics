"""Build a local file reader for aligned native camera films and ordered planning decisions."""
import csv,json,sys
from pathlib import Path
import numpy as np
from PIL import Image
from protocol import sha,save

def film_panel(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(4,4,figsize=(10,9),layout='constrained')
    for row,(suite,phase) in enumerate((('spatial','frozen'),('spatial','joint'),('10','frozen'),('10','joint'))):
        with np.load(root/'records'/f'{suite}_00_05_{phase}_geometry_11.npz') as f:
            rgb=f['images'];time=f['time'];n=int(f['steps'])
            for j,t in enumerate([0,48,96,n]):
                ax=axes[row,j];i=max(0,np.searchsorted(time,t,side='right')-1);ax.imshow(rgb[i]);ax.set_xticks([]);ax.set_yticks([])
                ax.set_title(f'Control {time[i]}',fontsize=10)
                if j==0:ax.set_ylabel(('Familiar' if suite=='spatial' else 'Held out')+' · '+phase,fontsize=11)
                if j==3:ax.set_xlabel(('Completed' if f['success'] else 'Horizon reached')+f' · {len(f["cuts"])} plans',fontsize=9)
    fig.suptitle('Original and jointly trained cameras with the geometric clock',fontsize=17)
    fig.supxlabel('Prespecified task 0 in Spatial and LIBERO-10 · initialization 5 · training seed 11 · same physical reset within each task',fontsize=9)
    fig.savefig(root/'native_film_panel.pdf',bbox_inches='tight');plt.close(fig)

def make(root):
    report=json.loads((root/'native_results.json').read_text());rows=list(csv.DictReader((root/'native_trials.csv').open()))
    offline=json.loads((root.parent/'dec29_joint_pixels/summary.json').read_text())['arms']
    unseen=[r for r in rows if r['cohort']=='withheld']
    unchanged=sum(int(r['gripper_command_switches'])==0 for r in unseen)
    successes=[r for r in rows if r['success']=='1']
    names=sorted({r['instruction'] for r in successes})
    headline=(f"Updating the camera reduced the geometric policy’s normalized action error on held-out demonstration windows from {offline['frozen_geometry']['mean']:.3f} to {offline['joint_geometry']['mean']:.3f}. "
              f"Both policies completed 0 of 60 held-out native trials. Across all six arms, {unchanged} of {len(unseen)} held-out rollouts kept the gripper command at the same sign throughout. "
              f"The {len(successes)} successful familiar-task executions all came from the instruction “{names[0]}”.")
    assert len(names)==1
    dest=root/'films';dest.mkdir(exist_ok=True);metadata=[]
    for r in rows:
        with np.load(root/r['film']) as f:
            t=f['time'].tolist();cuts=f['cuts'].tolist()
            path=dest/(r['id']+'.webp')
            if not path.exists():
                frames=f['images']
                sheet=Image.new('RGB',(8*144,((len(frames)+7)//8)*144))
                for j,frame in enumerate(frames):
                    sheet.paste(Image.fromarray(frame).resize((144,144),Image.Resampling.LANCZOS),(144*(j%8),144*(j//8)))
                sheet.save(path,'WEBP',quality=82,method=2)
            metadata.append(dict(k=r['id'],co=r['cohort'],s=r['suite'],t=int(r['task']),i=int(r['init']),z=int(r['seed']),a=r['phase']+'_'+r['head'],ok=int(r['success']),step=int(r['controls']),times=t,cuts=cuts,lang=r['instruction']))
    html=Path(__file__).with_name('viewer.html').read_text().replace('__RECORDS__',json.dumps(metadata,separators=(',',':'))).replace('__REPORT__',json.dumps(report,separators=(',',':'))).replace('__NATIVE_HEADLINE__',headline)
    (root/'index.html').write_text(html);film_panel(root)
    by=report['cohorts']
    text=['# Joint camera training in native LIBERO','',headline,'','Each arm issued exactly two plans per complete 24-control block. The cameras observed the real simulated robot at every control. Each method received the same initial camera and MuJoCo state on each matched start. Success is the original task predicate.','',
          '| Camera | Timing | Six familiar tasks | Ten held-out tasks |','|---|---|---:|---:|']
    for a in ('frozen_fixed','joint_fixed','frozen_direct','joint_direct','frozen_geometry','joint_geometry'):
        v,w=(by[k][a] for k in ('source','withheld'));text.append(f"| {a.split('_')[0]} | {a.split('_')[1]} | {v['success']}/{v['total']} | {w['success']}/{w['total']} |")
    for co in ('source','withheld'):
        text+=['',f'## {co.capitalize()} paired comparisons','']
        for k,v in by[co]['comparisons'].items():
            a,b=k.split('__minus__');l,h=100*np.array(v['ci95']);text.append(f"- {a.replace('_',' ')} minus {b.replace('_',' ')} moved completion by {100*v['mean']:+.1f} percentage points (task-bootstrap 95% interval {l:+.1f} to {h:+.1f}). Wins/losses {v['better']}/{v['worse']}.")
    v=report['verified'];text+=['','## Measurement','',f"The verifier checked all {v['native_episodes']} trajectories, {v['complete_blocks']:,} complete scheduling blocks, and every stored camera film. Across 90 source/withheld archive replay checks spanning 18 trained variants, the lowest camera cosine was {v['lowest_camera_cache_cos']:.8f} and the largest native streaming action discrepancy was {v['max_live_action_error']:.2g}.",
        '','The simulator operates on the archived native object and goal states. Source instructions were seen during motor training. The withheld cohort contains the ten separate LIBERO-10 commands. Familiarity from pretraining is unknown. Each instruction contributes six outcomes per variant across two starts and three trained seeds. Intervals resample the observed instructions. Identical outcomes on every paired start yield a zero-width empirical interval, including when both methods failed throughout the panel.',
        '','[Play matched camera films](index.html) · [Standalone film figure](native_film_panel.pdf) · [Per-episode camera, model and success](native_trials.csv) · [Complete estimates and audit](native_results.json) · [Numerical parity diagnostic](precision_receipt.json)']
    (root/'FINDINGS.md').write_text('\n'.join(text)+'\n')
    save(root/'reader_receipt.json',dict(page=sha(root/'index.html'),films=len(metadata),source_rgb='256x256 lossless NPZ at eight-control intervals and native endpoint',quicklook='144x144 WebP photographic montage for local browser',results=sha(root/'native_results.json')))

if __name__=='__main__':make(Path(sys.argv[1]))
