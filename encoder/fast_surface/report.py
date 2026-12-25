"""Compile matched numerical evidence and the illustrated camera deployment report."""
import argparse
import base64
import io
import json
from pathlib import Path
from shutil import copy2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def read(p):return json.loads(p.read_text())


def summarize(root):
    bridge=root/'innovation'
    timing=read(root/'timing/summary.json')['serial'];bt=read(bridge/'timing.json')['methods']
    sets={'dense':(root,['teacher'],timing['teacher']),'small':(root,[f'semantic_motion_s{s}' for s in (11,22,33)],timing['semantic_motion_s11']),
          'single_frame':(root,[f'frame_s{s}' for s in (11,22,33)],timing['frame_s11']),
          'language':(root,[f'language_clock_s{s}' for s in (11,22,33)],timing['language_clock_s11']),
          'initial_anchor':(root,[f'start_anchor_s{s}' for s in (11,22,33)],timing['start_anchor_s11']),
          'sparse4':(root,['sparse4'],timing['sparse4']),'sparse8':(root,['sparse8'],timing['sparse8']),
          'hold':(bridge,['hold'],bt['hold']),'velocity':(bridge,['velocity'],bt['velocity']),
          'innovation':(bridge,[f'pixels_s{s}' for s in (11,22,33)],bt['pixels_s11']),
          'masked':(bridge,[f'no_current_pixels_s{s}' for s in (11,22,33)],bt['no_current_pixels_s11'])}
    reference=np.load(root/'unseen/teacher.npz');groups=reference['info'][:,0]
    vals={};task_values={};official_rows=np.load(bridge/'unseen/hold.npz')['official_ids'][:,0]
    for key,(src,names,speed) in sets.items():
        packets=[read(src/'unseen'/f'{n}.json') for n in names];choices=[np.load(src/'unseen'/f'{n}.npz') for n in names]
        state=np.mean([[row['standardized_mae'] for row in p['episodes']] for p in packets],axis=0)
        eps=packets[0]['episodes'];ep_tasks=np.array([r['task'] for r in eps]);nframes=np.array([r['frames'] for r in eps])
        vals[key]=dict(state_mae=float(np.average(state,weights=nframes)),centered=float(np.mean([r['state']['centered_motion_error'] for r in packets])),ms=speed['ms_per_control'])
        task_values[key]=dict(state_mae=np.array([np.average(state[ep_tasks==g],weights=nframes[ep_tasks==g]) for g in np.unique(ep_tasks)]))
        for mode in ('geometry','free'):
            original=reference[mode];actual=np.stack([z[mode] for z in choices]);success=(actual==original).mean(0)
            non=original!=10;k=packets[0]['official'][mode]
            mean=lambda field:float(np.mean([r['official'][mode][field] for r in packets]))
            vals[key][mode]=dict(exact=float(success.mean()),teacher_non_deadline_fraction=float(non.mean()),non_deadline_exact=float(success[non].mean()),
                                 kappa=float(np.mean([r['all_blocks'][mode]['kappa'] for r in packets])),real_windows=mean('exact'),motor_cost=mean('motor_cost'))
            task_values[key][mode+'_exact']=np.array([success[groups==g].mean() for g in np.unique(groups)])
            if 'costs' in k:
                costs=np.mean([r['official'][mode]['costs'] for r in packets],axis=0)
                task_values[key][mode+'_motor_cost']=np.array([costs[official_rows==g].mean() for g in np.unique(official_rows)])
    rng=np.random.default_rng(92993);diff={}
    for ref in ('hold','velocity','masked'):
        diff[ref]={}
        for metric,v in task_values['innovation'].items():
            d=v-task_values[ref][metric];rs=rng.choice(d,(10000,len(d))).mean(1)
            diff[ref][metric]={'task_macro':float(d.mean()),'cluster95':np.percentile(rs,[2.5,97.5]).tolist()}
    return dict(heldout=read(root/'unseen/complete.json'),table=vals,paired_innovation_minus=diff,
                native_selection=read(bridge/'native_candidate.json'),cache_audit=read(root/'cache_audit/summary.json'),
                refinement=read(root/'cost_refinement/test.json')['differences'],primary_timing=read(root/'timing/summary.json'),bridge_timing=read(bridge/'timing.json'))


def native(root):
    source=root/'native_deployment';paths=sorted((source/'native').glob('*.json'))
    if len(paths)!=30:return dict(complete=False,n=len(paths),registered=30)
    records=[read(p) for p in paths];summary={};pairs=[]
    for mode in ('geometry','free','fixed8'):
        bins=[r for r in records if r['mode']==mode];timings=[];shadows=[];flags=[]
        for record in bins:
            key=f"t{record['task']:02d}_i{record['init']:02d}_{mode}"
            with np.load(source/'native'/f'{key}.npz') as f:
                timings.append(f['timing'])
                if 'shadow_timing' in f:
                    shadows.append(f['shadow_timing']);n=int(f['steps']//16)
                    for b in range(n):
                        a=f['cuts'];s=f['shadow_cuts'];j=16*b
                        flags.append(int(a[(a>=j)&(a<j+16)][1])==int(s[(s>=j)&(s<j+16)][1]))
        timing=np.concatenate(timings);win=sum(bool(r['success']) and not bool(r['reference_success']) for r in bins)
        loss=sum(not bool(r['success']) and bool(r['reference_success']) for r in bins)
        summary[mode]=dict(n=len(bins),success=sum(int(r['success']) for r in bins),dense_success=sum(int(r['reference_success']) for r in bins),
                           calls=sum(r['calls'] for r in bins),dense_calls=sum(r['reference_calls'] for r in bins),steps=sum(r['steps'] for r in bins),
                           dense_steps=sum(r['reference_steps'] for r in bins),paired_wins=win,paired_losses=loss,byte_identical_initial_plans=sum(r['parity']['first_plan_byte_identical'] for r in bins),
                           exact_trajectories=sum(r['parity']['entire_trajectory_same'] for r in bins),mean_ms=timing.mean(0).tolist(),tick_p95_ms=np.percentile(timing,95,axis=0).tolist(),
                           shadow_dense_camera_clock_ms=np.concatenate(shadows).mean(0).tolist() if shadows else None,shadow_clock_agreement=float(np.mean(flags)) if flags else None)
        delta=np.array([int(r['success'])-int(r['reference_success']) for r in bins],dtype=float)
        bootstrap=np.random.default_rng(64391).choice(delta,(10000,len(delta))).mean(1)
        summary[mode].update(success_delta=float(delta.mean()),paired_ten_task95=np.percentile(bootstrap,[2.5,97.5]).tolist(),
                             calls_per_100_commands=100*sum(r['calls'] for r in bins)/sum(r['steps'] for r in bins))
        if shadows:
            dense_shadow=np.concatenate(shadows).sum(1)
            summary[mode].update(shadow_dense_clock_including_camera_ms=float(dense_shadow.mean()),
                                 candidate_clock_including_camera_ms=float(timing[:,:2].sum(1).mean()),
                                 mean_shadow_state_raw_mae=float(np.average([r['parity']['shadow_dense_state_mae'] for r in bins],weights=[r['steps'] for r in bins])),
                                 matched_trajectory_dense_total_time_estimate_ms=float(np.mean(timing[:,4]-timing[:,:2].sum(1)+dense_shadow)))
    for mode in ('geometry','free'):
        key=f't00_i14_{mode}'
        with np.load(source/'native'/f'{key}.npz') as f,np.load(source/'reference'/f'{key}.npz') as ref:
            def jpg(v):
                stream=io.BytesIO();Image.fromarray(v).save(stream,format='JPEG',quality=78)
                return base64.b64encode(stream.getvalue()).decode('ascii')
            pairs.append(dict(mode=mode,task=0,init=14,candidate_frames=[jpg(v) for v in f['rgb']],dense_frames=[jpg(v) for v in ref['rgb']],
                              candidate_t=f['frame_times'].tolist(),dense_t=ref['frame_times'].tolist(),candidate_success=bool(f['success']),dense_success=bool(ref['success'])))
    return dict(complete=True,table=summary,n=len(records),timing_columns=['camera','clock','motor_rpc','simulator','control_total'],examples=pairs)


def figure(root,report,data):
    x=data['examples'][0];m=x['model'];colors={'teacher':'#153c4b','small':'#bb5c39','hold':'#498873','innovation':'#5d62a8'}
    fig=plt.figure(figsize=(11.6,8),layout='constrained');grid=fig.add_gridspec(3,4,height_ratios=[.86,1.12,.96])
    for j,tick in enumerate([0,6,8,10]):
        ax=fig.add_subplot(grid[0,j]);im=Image.open(io.BytesIO(base64.b64decode(x['frames'][15+tick])));ax.imshow(im);ax.set_xticks([]);ax.set_yticks([])
        ax.set_title(('A    ' if j==0 else '')+f'Command {tick}'+(' · measure DINO' if tick%8==0 else ''),loc='left',fontsize=10)
    ax=fig.add_subplot(grid[1,:2]);angles=np.array([.42,.18]);co,si=np.cos(angles[0]),np.sin(angles[0])
    for k,label in [('teacher','Dense DINO surface'),('small','Small RGB model'),('hold','Sparse measurement, hold'),('innovation','Sparse measurement, predict')]:
        xyz=np.array(m[k]['points']);xs=xyz[:,0]*co-xyz[:,2]*si;ys=xyz[:,1]+.14*(xyz[:,0]*si+xyz[:,2]*co)
        ax.plot(xs,ys,c=colors[k],label=label,lw=1.7);ax.scatter(xs[-1],ys[-1],s=16,color=colors[k])
    ax.set_title('B    One shared visual coordinate system',loc='left',fontsize=11);ax.set_xlabel('Projected source PCA');ax.set_ylabel('Projected source PCA');ax.legend(frameon=False,fontsize=8)
    ax=fig.add_subplot(grid[1,2:]);ticks=np.arange(6,11);ax.plot(ticks,x['cost'],color='#244752',marker='o')
    for which,off in [('teacher',-.12),('innovation',.12)]:
        c=m[which]['cuts']['geometry'];ax.scatter(c+off,x['cost'][c-6],c=colors[which],s=70,marker='D',label=which)
    ax.set_xticks(ticks);ax.set_xlabel('Second genuine plan at command');ax.set_ylabel('Released motor command error');ax.legend(frameon=False,fontsize=8);ax.set_title('C    Five feasible real π0.5 plans',loc='left',fontsize=11)
    ax=fig.add_subplot(grid[2,:2]);lab=['Small RGB','Sparse hold','Sparse prediction'];keys=['small','hold','innovation'];y=np.arange(3)
    ax.barh(y,[report['table'][k]['state_mae'] for k in keys],color=[colors['small'],colors['hold'],colors['innovation']]);ax.set_yticks(y,lab);ax.invert_yaxis();ax.set_xlabel('Held-out standardized state error');ax.set_title('D    Reconstructing the full state',loc='left',fontsize=11)
    ax=fig.add_subplot(grid[2,2:]);mth=['dense','cached_dense','hold','pixels_s11'];time=report['bridge_timing']['methods'];ax.barh(np.arange(4),[time[k]['ms_per_control'] for k in mth],color=['#234c55','#52808c',colors['hold'],colors['innovation']]);ax.set_yticks(range(4),['Dense teacher','Cached teacher','Sparse hold','Sparse prediction']);ax.invert_yaxis();ax.set_xlabel('Camera-to-state milliseconds per command');ax.set_title('E    Actual matched source-camera time',loc='left',fontsize=11)
    fig.suptitle('Fast camera states for a frozen action-token boundary rule',ha='left',x=.02,fontsize=17,weight='bold')
    fig.supxlabel(f'A–C show the first predefined withheld instruction and eligible window, expert frame {x["origin"]}, episode {x["id"]}. Shapes in B share source-fitted PCA axes.\nD covers 101,469 held-out frames. E measures 800 native-sized camera frames per method on one shared RTX 4090; policy and simulation are timed separately.',ha='left',x=.02,fontsize=9)
    for fmt in ('pdf','svg','png'):fig.savefig(root/f'fast_camera.{fmt}',dpi=165,facecolor='white')
    plt.close(fig)


def main(path):
    data=read(path/'display_data.json');report=summarize(path);nat=native(path)
    (path/'summary.json').write_text(json.dumps(report,indent=2))
    (path/'native_summary.json').write_text(json.dumps({k:v for k,v in nat.items() if k!='examples'},indent=2))
    payload=dict(report=report,data=data,native=nat)
    (path/'evidence.js').write_text('window.evidence='+json.dumps(payload,separators=(',',':'))+';')
    copy2(Path(__file__).with_name('fast.html'),path/'index.html');figure(path,report,data)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);args=p.parse_args();main(args.root)

