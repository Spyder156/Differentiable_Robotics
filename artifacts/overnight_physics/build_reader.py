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
      ('clock','Frozen π0.5 motor','Same released motor and noise stream in every row. The proposed methods decide when to request its next ten-command sequence.'),
      ('active','Does better training data improve timing?','The random and active cohorts add the same number of training labels. The active sampler chooses source states in which the freshly proposed commands differ most from the existing plan. Each row reports new, clean deployment starts.'),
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
    reference=list((croot/'reference').glob('*.npz'));forks=list((croot/'forks').glob('*.npz'))
    source=croot/'source_credit.json';smoke=croot/'smoke.log'
    if smoke.exists():
        d=json.loads(smoke.read_text().splitlines()[-1]);parts.append(dict(name='Verified · physical perturbation',color='positive',
            text=f"A three-tick force on the same object created {100*d['max_displacement_m']:.1f} cm of separation under identical commands. The pre-force histories matched. This establishes the physical intervention."))
    parts.append(dict(name='Counterfactual boundary credit',text=f'{len(reference)} reference trajectories and {len(forks)} single-choice continuations are archived. Each comparison replays the same physical prefix before issuing the next motor plan early or late.'))
    cadence=croot/'cadence_raw.json'
    if cadence.exists():
        d=json.loads(cadence.read_text());m=d['summary'];a=m['adjacent'];b=m['arc']
        parts.append(dict(name='Verified · sampling sensitivity',color='positive',text=f"Across {a['windows']} validation windows, keeping every second frame changed the adjacent-frame turn by {a['mean_absolute_change_2x']:.3f} on average. Measuring over equal traveled distances changed it by {b['mean_absolute_change_2x']:.3f}. Both calculations use the same full-space visual path.",href='../clock/cadence_raw.json'))
    if (out/'force-control.rrd').exists():parts.append(dict(name='Native replay',text='Open the synchronized camera observations, physical end-effector path, boundary times and seven motor commands in Rerun.',href='force-control.rrd'))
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
        if candidates:href='../'+str(sorted(candidates,key=lambda x:(len(x.parts),str(x)))[0].relative_to(root))
        parts.append(dict(name=title,text=text,href=href))
    complete=all((root/s/'closure.json').exists() for s in ('clock','joint'))
    d=dict(updated=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M'),
       status=('Both timing cohorts are complete and their files match the producing workers.' if complete else
          'Live archive. Each denominator counts completed files available in this snapshot. Comparisons use only shared starts.'),
       clips=clips,sections=sections,parts=parts)
    template=Path(__file__).with_name('reader.html').read_text()
    html=template.replace('__DATA__',json.dumps(d,separators=(',',':')).replace('</','<\\/'))
    tmp=out/'index.part';tmp.write_text(html);tmp.replace(out/'index.html')
    print(out/'index.html')
if __name__=='__main__':build(Path(sys.argv[1]))
