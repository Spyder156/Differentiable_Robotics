"""Render a self-contained local research reader around verified trajectories."""
import datetime,json,sys
from pathlib import Path
import numpy as np
from film import examples
from score import main as scored

def build(root):
    scored(root);out=root/'reader';clips=examples(root,out)
    scores=json.loads((root/'native_scores.json').read_text())
    parts=[];sections=[];croot=root/'clock';jroot=root/'joint'
    for kind,title,note in [
      ('clock','Frozen π0.5 motor','The 12 instructions have 36 unique physical starts. Twelve of those starts also have an applied-force condition, giving 48 matched trials. Learned clocks each deploy one three-seed ensemble. The released motor and its random noise stream are shared.'),
      ('active','Does better training data improve timing?','The random and active cohorts add the same number of training labels. The active sampler chooses source states in which the freshly proposed commands differ most from the existing plan. Each row reports new, clean deployment starts.'),
      ('metric','Which full-dimensional geometry?','Re-encode the same source frames in FP32. Compare native units, standardized units and a source-measured optical reliability weight, using all 2,304 dimensions. The FP16 storage control uses the same pooled source labels.'),
      ('time','Measured demonstration time','Archived demonstrations use 0.10 seconds per sample. Native simulation uses 0.05 seconds per control tick. These four otherwise matched fits correct the earlier assumption of 0.05 seconds on demonstrations. Original and corrected rows use the same designated 24 starts.'),
      ('time_new','Timing correction on fresh starts','Fourteen clean physical starts are separate from the original comparison. The nominal direct gate and both corrected heads share the same released motor.'),
      ('joint_time','Seconds in the ordered motor loss','Refit the one actor whose displacement head uses elapsed seconds. Keep all demonstration batches, optimizer steps, initial states and timing controls paired.'),
      ('replication','Transfer to ten new instructions','All ten LIBERO-Goal tasks were excluded from clock fitting and model selection. A yoked control replays the turns from another initial state of the same task.'),
      ('strong','Full-width ACT with learned timing','The source ACT issues exactly the same twenty commands before adaptation. Fixed, direct and turn variants then receive identical additional source training. This cohort targets one plan per ten controls.'),
      ('renewal','Free-running chunks','A learned policy can issue a fresh plan on any tick from age two through ten. Training sets a target rate of one plan per six ticks. Actual calls and successes are reported together.'),
      ('joint','Jointly trained motor and timing','Every row has its own trained controller except the duration-draw controls, which keep the same trained motor and sample a source-matched chunk length.')]:
        names=scores[kind]['methods'];rows=[]
        for name,v in names.items():
            if v:
                row=[name,str(v['solves'])+' / '+str(v['n']),v['task_count'],round(100*v['calls']/v['controls'],1)]
                if kind=='clock':row+=[' / '.join(map(str,v['conditions'].get(c,[0,0]))) for c in ('clean','force')]
                rows.append(row)
        sections.append(dict(title=title,note=note,head=['Controller','Complete goals','Task identities','Plans / 100 ticks']+(['Clean','Applied force'] if kind=='clock' else []),rows=rows))
        if kind in ('clock','replication'):
            schedules=[];runtime=[]
            for comparison,v in scores[kind]['contrasts'].items():
                x=v.get('schedules',{})
                if x and comparison in ('prefix_turn vs prefix_direct','prefix_turn vs fixed6','prefix_turn vs yoked_turn'):
                    schedules.append([comparison,x['different'],v['n'],x['different_same_outcome'],x['median_first_difference_tick']])
            if schedules:sections.append(dict(title='Did the two robots actually replan at different times?',note='Compare each pair until the shorter episode ends. A changed plan time can lead to the same final task outcome. The last column uses only physically divergent schedules.',head=['Comparator','Different schedules','Pairs','Different schedules with same outcome','Median first difference (tick)'],rows=schedules))
            for k in ('fixed6','full10','prefix_direct','prefix_turn'):
                t=names.get(k,{}).get('timing',{});cost=t.get('clock_ms_per_decision')
                if t:runtime.append([k,round(t['planner_ms_per_call'],1),round(cost[0],1) if cost else '—',round(cost[1],1) if cost else '—',round(cost[2],1) if cost else '—'])
            if runtime:sections.append(dict(title='Measured inference time',note='Mean wall-clock milliseconds on the shared study GPU. Camera preparation, three-seed timing inference and extra diagnostic logging are itemized per timing decision. Motor time is per expensive plan request.',head=['Method','Motor (ms)','Camera and inputs (ms)','Mixer (ms)','Diagnostics (ms)'],rows=runtime))
        if kind in ('joint','renewal','strong'):
            acquisition=[[k,v['acquisition']['contacts'],v['acquisition']['grasps'],v['acquisition']['lifts'],v['acquisition']['eligible']] for k,v in names.items() if v]
            if acquisition:sections.append(dict(title='Named object acquisition',note='A lift requires bilateral grasp and at least 25 mm of rise at the same recorded tick. Fixture-only tasks are excluded from the eligible count.',head=['Controller','Touched','Grasped','Held lift','Eligible'],rows=acquisition))
        rows=[]
        for k,v in scores[kind]['contrasts'].items():
            if 'w' not in v:continue
            if kind=='joint' and any(token in k for token in ('duration_draw','detached')):continue
            rows.append([k,str(v['w'])+' / '+str(v['l'])+' / '+str(v['t']),v['n'],
                ' to '.join(f'{100*p:+.1f}' for p in v['task_bootstrap95'])])
        if rows:sections.append(dict(title='Matched outcomes',note='Percentage-point interval over task identities.',head=['Comparison','Wins / losses / ties','Shared starts','95% interval'],rows=rows))
    cross=[]
    for name,x in scores['strong'].get('released_motor',{}).items():
        v=x.get('paired')
        if v:cross.append([name,f"{v['a']}/{v['n']}",f"{v['b']}/{v['n']}",len(x['mismatches']),str(v['w'])+' / '+str(v['l'])])
    if cross:sections.append(dict(title='Released π0.5 and the miniature ACT on identical resets',note='All overlapping clean starts are included when exterior, wrist and measured robot-state hashes match. The released motor uses an additional wrist camera and different pretraining. This is a deployment comparison. It cannot attribute a performance gap to the timing mechanism.',head=['ACT variant','ACT solves','Released π0.5 solves','Reset mismatches','ACT wins / losses'],rows=cross))
    cam_report=root/'camera/analysis.json'
    if cam_report.exists():
        metrics=json.loads(cam_report.read_text()).get('physical_forks',{}).get('8_all_clean',{}).get('rows',{})
        labels={'DINO':'Released DINOv2','original':'Original INERTIA v1c','attention_physical':'Attention with physics labels','displacement':'Finite displacement','observer':'Position / velocity observer'}
        cam_rows=[]
        for key,title in labels.items():
            if key in metrics:
                hit,hand,jaw=metrics[key]['mean'];cam_rows.append([title,f'{100*hit:.1f}%',f'{hand:.2f}',f'{jaw:.2f}',metrics[key]['observations']])
        if cam_rows:sections.append(dict(title='What physical change is visible?',note='From one physical state, execute seven alternative commands. A source-trained image readout identifies which command ran and estimates hand and jaw displacement eight ticks later. The native-task success tables answer a separate question.',head=['Camera','Command identified','Hand error (mm)','Jaw error (mm)','Held-out starts'],rows=cam_rows))
    motor_report=root/'actor/native_scores.json'
    if motor_report.exists():
        results=json.loads(motor_report.read_text());motor_rows=[]
        for k,v in results['groups'].get('familiar',{}).items():
            u=results['groups'].get('unseen',{}).get(k,{})
            if u:motor_rows.append([k,f"{v['successes']} / {v['trials']}",f"{u['successes']} / {u['trials']}",f"{u['held_lift_25mm']} / {u['eligible']}"])
        if motor_rows:sections.append(dict(title='Strong ACT with the same fixed execution rule',note='Each motor predicts twenty commands and executes ten. Familiar instructions and the ten instructions excluded from its demonstrations have separate denominators. Rows accumulate completed runs across fit seeds.',head=['Mixer','Familiar solves','Unseen solves','Unseen held lifts'],rows=motor_rows))
    if cam_report.exists() and 'DINO' in metrics and 'original' in metrics:
        raw=metrics['DINO']['mean'];orig=metrics['original']['mean']
        parts.append(dict(name='Verified · physical image readout',color='positive',
            text=f"At eight ticks, the same source-trained type of readout identified the executed command {100*orig[0]:.1f}% of the time with original INERTIA and {100*raw[0]:.1f}% with released DINO. Hand displacement errors were {orig[1]:.1f} and {raw[1]:.1f} mm, respectively.",href='../camera/index.html'))
        if 'displacement' in metrics:
            fresh=metrics['displacement']['mean']
            parts.append(dict(name='Mixed · newer physical initialization',color='mixed',
                text=f"The finite-displacement encoder reduced jaw error from {orig[2]:.1f} to {fresh[2]:.1f} mm. Its hand error rose from {orig[1]:.1f} to {fresh[1]:.1f} mm on the same comparison.",href='../camera/index.html'))
    for k,label,count in [('clock','Frozen motor · geometric timing',48),('joint','Joint motor · geometric timing',240),('renewal','Free-running motor · geometric timing',240),('strong','Strong ACT · geometric timing',240)]:
        key='prefix_turn vs prefix_direct' if k=='clock' else 'across seeds turn vs direct'
        paired=scores[k]['contrasts'].get(key)
        if paired:
            lo,hi=paired['task_bootstrap95'];n=paired['n'];done=n==count
            color='positive' if done and lo>0 else ('negative' if done and hi<0 else 'mixed')
            status='Complete comparison' if done else 'Partial comparison'
            parts.append(dict(name=label,color=color,text=f"{status} over {n} paired starts and seed runs. Task-averaged success difference against the direct gate was {100*paired['paired_task_mean']:+.1f} percentage points. The task-level 95% interval runs from {100*lo:+.1f} to {100*hi:+.1f} points.",href='../native_scores.json'))
    from first_change import run as first_changes
    for panel,result in first_changes(croot).items():
        follow=result['horizons'].get('8');late=result['horizons'].get('60')
        if follow:
            text=(f"All {result['prefix_actions_identical']} matched pairs with identical earlier actions had the same motor input history up to the first timing difference. Eight controls later the median hand separation was {follow['median_hand_mm']:.1f} mm. The two policies had issued opposite jaw-command signs on {follow['gripper_disagreements']} of {follow['starts']} trajectories in those eight controls.")
            if late:text+=f" By sixty controls the median separation was {late['median_hand_mm']:.1f} mm among {late['starts']} pairs still observable."
            parts.append(dict(name='Physical consequence of the first timing change · '+('primary panel' if panel=='rollout' else 'transfer suite'),text=text,href='../clock/first_timing_change.json'))
    from component_cards import cards
    parts.extend(cards(root))
    from followups import integrate
    integrate(root,sections,parts)
    reference=list((croot/'reference').glob('*.npz'));forks=list((croot/'forks').glob('*.npz'))
    source=croot/'source_credit.json';smoke=croot/'smoke.log'
    if smoke.exists():
        d=json.loads(smoke.read_text().splitlines()[-1]);parts.append(dict(name='Verified · physical perturbation',color='positive',
            text=f"A three-tick force on the same object created {100*d['max_displacement_m']:.1f} cm of separation under identical commands. The pre-force histories matched. This establishes the physical intervention."))
    parts.append(dict(name='Counterfactual boundary credit',text=f'{len(reference)} reference trajectories and {len(forks)} single-choice continuations are archived. Each comparison replays the same physical prefix before issuing the next motor plan early or late. The training target weights terminal success by 0.70, subsequent native goal predicates by 0.20 and time saved by 0.10.'))
    cadence=croot/'cadence_raw.json'
    if cadence.exists():
        d=json.loads(cadence.read_text());m=d['summary'];a=m['adjacent'];b=m['arc']
        parts.append(dict(name='Verified · sampling sensitivity',color='positive',text=f"Across {a['windows']} validation windows, keeping every second frame changed the adjacent-frame turn by {a['mean_absolute_change_2x']:.3f} on average. Measuring over equal traveled distances changed it by {b['mean_absolute_change_2x']:.3f}. Both calculations use the same full-space visual path.",href='../clock/cadence_raw.json'))
    if (out/'force-control.rrd').exists():parts.append(dict(name='Native replay',text='Open the synchronized camera observations, physical end-effector path, boundary times and seven motor commands in Rerun.',href='force-control.rrd'))
    selection=out/'replay_selection.json'
    if selection.exists():
        choices=json.loads(selection.read_text())
        descriptions={'10':'Geometric schedule alone completes the task','01':'Direct gate alone completes the task','11':'Both schedules complete the task','00':'Both schedules miss'}
        for code,label in descriptions.items():
            path=out/f'timing-{code}.rrd'
            if path.exists():
                name=choices['case_files'][code];count=choices['counts'][code]
                parts.append(dict(name=label,text=f"{count} of 48 paired starts had this outcome. This recording shows {name[:-4]}, the alphabetically first case in that group. Explore both cameras, executed controls, ordered plans, goal clauses and the full enriched states.",href=path.name))
    if source.exists():
        p=json.loads(source.read_text())['pairs']
        for split,rows in p.items():
            n=len(rows);w=sum(r['terminal_delta']==1 for r in rows);l=sum(r['terminal_delta']==-1 for r in rows)
            parts.append(dict(name=split.title()+' · terminal credit',text=f'{w} of {n} matched decisions changed task failure to success when replanning early. {l} changed success to failure. The remaining pairs agreed on final success.'))
    for key,title,text in [('camera','INERTIA and physical motion','Tests ordered finite motion, scene semantics, fast contact changes and the original image encoder.'),
          ('actor','Attention and the action decoder','Tests goal-conditioned memory, causality and patch correspondence with a common fixed-ten execution rule.'),
          ('evidence','Did the object stay in the gripper?','Tests matched commands with different physical outcomes, evidence timing, and recovery against native ground truth.')]:
        p=root/key;href=None
        candidates=[v for v in p.rglob('*.html') if not any(n in v.parts for n in ('code','data','worker','inputs','models'))] if p.exists() else []
        preferred={'actor':['site/index.html','index.html'],'camera':['index.html'],'evidence':['site/index.html','index.html','preview/index.html']}[key]
        first=next((p/n for n in preferred if (p/n).is_file()),None)
        if first or candidates:href='../'+str((first or sorted(candidates,key=lambda x:(len(x.parts),str(x)))[0]).relative_to(root))
        parts.append(dict(name=title,text=text,href=href))
    complete=all((root/s/'closure.json').exists() for s in ('clock','joint'))
    d=dict(updated=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M'),
       status=('Both timing cohorts are complete and their files match the producing workers.' if complete else
          'Live archive. Each denominator counts completed files available in this snapshot. Comparisons use only shared starts.'),
       clips=clips,sections=sections,parts=parts)
    summary=[]
    for k,label,expected in [('clock','Released π0.5 · 12 held-out tasks',48),('replication','Released π0.5 · new ten-task suite',50),('joint','Jointly trained motor · anchored chunks',240),('renewal','Jointly trained motor · free chunks',240),('strong','Pretrained ACT · free chunks',240)]:
        methods=scores[k]['methods']
        if k in ('clock','replication'):
            names=['prefix_turn','prefix_direct','fixed6'];series=[[methods.get(name,{})] for name in names]
        else:
            series=[[methods.get(f'{m}_{s}_{m}',{}) for s in (11,22,33)] for m in ('turn','direct','fixed')]
        if not any(v for col in series for v in col):continue
        ns=[sum(v.get('n',0) for v in col) for col in series];values=[sum(v.get('solves',0) for v in col) for col in series]
        summary.append([label,*[f'{v}/{n}' if n else 'Pending' for v,n in zip(values,ns)],'Complete' if all(n==expected for n in ns) else 'Accumulating'])
    from morning_brief import build as morning_brief
    if morning_brief(root):
        parts.insert(0,dict(name="Internal research brief · the evidence for a larger study",color="positive",text="One page with the architecture hypothesis, paired whole-task comparisons, the strongest memory intervention, and the limit of geometric generalization.",href="morning-brief.html"))
    from takeaways import takeaways
    d['takeaways']=takeaways(root,scores)
    d['summary']=summary
    if (out/'mixer-trace.rrd').is_file():
        parts.append(dict(name='Rerun · inside a bowl placement',color='mixed',text='Scrub the actual exterior camera, all four 2,304-coordinate streams, three retrospectively enriched states, ordered plans, applied actions and measured held lift. The playback reproduces every recorded bend at a real cutter decision.',href='mixer-trace.rrd'))
    for name, result in (("rescue","enabled a wine-bottle placement"),("reversal","spoiled a drawer placement")):
        path=f"mature-memory-{name}.rrd"
        if (out/path).is_file():
            parts.append(dict(name=f"Rerun · revising earlier tokens {result}",color="mixed",text="The two robot executions share twenty applied commands. Inspect both full camera recordings, measured robot state, entire 12-by-192 memory, ordered twenty-command plans and task predicates at the actual intervention.",href=path))
    template=Path(__file__).with_name('reader.html').read_text()
    figure=''
    if (out/'mixer-trace.png').exists():
        figure='<section><h2>Where the mixer introduces a turn</h2><figure style="margin:0"><a href="mixer-trace.pdf"><img src="mixer-trace.png" style="display:block;max-width:100%;height:auto" alt="Actual bowl placement and traces of raw, learned and enriched coordinates"></a><figcaption class="figcap">The left plot follows the latest token emitted at each tick, on common display axes. The deployed cutter instead measures three frame tokens after remixing them together at the current tick. The blue curve measures the bend between the three successively emitted tokens. Every bend uses all 2,304 coordinates. Purple changes only the query instruction on the recorded inputs.</figcaption></figure></section>'
    if (out/'camera-motion.png').exists():
        figure+='<section><h2>How much physical motion survives in the camera representation?</h2><figure style="margin:0"><a href="camera-motion.pdf"><img src="camera-motion.png" style="max-width:100%;height:auto" alt="One held-out filmed demonstration with camera trajectories and visual estimates of hand and finger motion"></a><figcaption class="figcap">Each encoder sees the same footage. Color progresses from purple to yellow with time. Display axes are fit separately on each camera’s training displacements. Each readout uses the full 2,304-coordinate difference between two frames to estimate hand travel and finger aperture change. Black traces are measured robot feedback.</figcaption></figure></section>'
    if (out/'optical-sampling.png').is_file():
        figure+='<section><h2>Can image formation explain a jagged visual path?</h2><figure style="margin:0"><a href="optical-sampling.pdf"><img src="optical-sampling.png" style="max-width:100%;height:auto" alt="Two renderings of the same robot scene, pixel-level edge details and full-dimensional turn measurements"></a><figcaption class="figcap">Both crops show the same 32 × 32 input pixels at one physical instant. The marked tile has the largest local image change around the center of the first registered film. The eight task points and their paired interval summarize every registered task. Each camera sees the same final 224 × 224 input shape.</figcaption></figure></section>'
    if (out/'solver-geometry.png').is_file():
        figure+='<section><h2>What the encoder sees between two robot commands</h2><figure style="margin:0"><a href="solver-geometry.pdf"><img src="solver-geometry.png" style="max-width:100%;height:auto" alt="Actual solver substep images and full-dimensional turn angles at four sampling intervals"></a><figcaption class="figcap">The two difference images show maximum absolute RGB-channel change, clipped at 30 levels for display. Every camera receives the same lossless solver images. Each plotted center has hand speed above 40 mm/s and less than ten degrees of hand turn at all four intervals. Scores average within an episode before averaging episodes.</figcaption></figure></section>'
    for panel, title in (("original","Can reward change the same fixed cutter’s decisions?"),("fresh","Does the fixed-cutter effect persist on fresh layouts?")):
        photo=f"fixed-cutter-{panel}"
        if (out/(photo+".png")).is_file():
            figure+=f'<section><h2>{title}</h2><figure style="margin:0"><a href="{photo}.pdf"><img src="{photo}.png" style="max-width:100%;height:auto" alt="Identical observation histories, bends from three pretrained and reward-trained mixers, and both actual terminal futures."></a></figure></section>'
    template=template.replace("__BRIEF_LINK__", '<a href="morning-brief.html">Morning brief</a>' if (out/"morning-brief.html").is_file() else "")
    template=template.replace('__MIXER_FIGURE__',figure)
    html=template.replace('__DATA__',json.dumps(d,separators=(',',':')).replace('</','<\\/'))
    tmp=out/'index.part';tmp.write_text(html);tmp.replace(out/'index.html')
    print(out/'index.html')
if __name__=='__main__':build(Path(sys.argv[1]))
