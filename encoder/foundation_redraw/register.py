"""Seal original test labels, all six scaling configurations, noise seeds and estimators."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
from shutil import copy2
import numpy as np
from collect import actual_cost,digest,seed


def register(scale,out):
    if (out/'new_costs').exists() and list((out/'new_costs').glob('*.npz')):raise RuntimeError('New random draws already exist')
    for name in ['code','windows','original']:(out/name).mkdir(parents=True,exist_ok=True)
    root=Path(__file__).parent
    for name in ('collect.py','analyze.py','register.py'):copy2(root/name,out/'code'/name)
    copy2(root/'launch.sh',out/'launch.sh')
    spec=json.loads((scale/'protocol.json').read_text());result=json.loads((scale/'heads/test.json').read_text())
    headlock=json.loads((scale/'heads/lock.json').read_text())
    if headlock['protocol']!=digest(scale/'protocol.json'):raise ValueError('Head registration differs from original scale task')
    for name,v in headlock['heads'].items():
        if digest(scale/'heads'/name)!=v['sha256']:raise ValueError('Original frozen clock differs')
    rows=[r for r in spec['windows'] if r['split']=='test'];names=[r['name'] for r in rows]
    if len(rows)!=200 or names!=result['keys'] or len(set(r['task'] for r in rows))!=10:raise ValueError('Wrong held-out panel')
    data=[];cases=[];allseeds=[]
    for row in rows:
        name=row['name'];src=scale/'windows'/f'{name}.npz';original=scale/'costs'/f'{name}.npz'
        if digest(src)!=row['sha256']:raise ValueError(name)
        source_target=out/'windows'/src.name;cost_target=out/'original'/original.name
        for a,b in [(src,source_target),(original,cost_target)]:
            if b.exists() and digest(a)!=digest(b):raise ValueError('Transported source differs')
            if not b.exists():copy2(a,b)
        pairs={str(draw):[seed(name,draw,ordinal) for ordinal in (0,1)] for draw in (0,1,2)};allseeds.extend(x for pair in pairs.values() for x in pair)
        with np.load(src) as w,np.load(original) as m:
            c=actual_cost(m['plans'],w['action'],np.maximum(np.asarray(spec['source_action_std']),.001))
            if list(map(int,m['noise_seeds']))!=pairs['0'] or not np.allclose(c,m['cost'],atol=1e-10,rtol=1e-9):raise ValueError('Original public plans or seeds changed')
            data.append(c)
        cases.append(dict(name=name,task=row['task'],episode=row['episode'],frame=row['frame'],input_sha256=digest(src),original_cost_sha256=digest(original),seeds=pairs))
    if len(set(allseeds))!=1200:raise ValueError('Noise namespaces overlap')
    original=np.stack(data);selections={}
    for tag in ('matched','exposure'):
        for level in (240,960,1920):
            for mode in ('geometry','free'):
                r=result['results'][tag][str(level)][mode];choice=np.array(r['chosen'])
                if len(choice)!=len(rows) or abs(original[np.arange(len(rows)),choice].mean()-r['mean'])>1e-6:raise ValueError('Frozen selection mean does not match original')
                selections[f'{tag}_{level}_{mode}']=choice.tolist()
    selections['fixed8']=[2]*len(rows)
    document=dict(utc=datetime.now(timezone.utc).isoformat(),question='How reliably does the downstream boundary label survive fresh diffusion noise on exactly the same physical observation and expert action?',
                  scope='200 previously studied held-out windows, twenty per task in ten tasks; fixed public pi0.5 weights, exact same semantic inputs and expert controls. Follow-up registered before either new draw.',
                  panel_sha256=digest(scale/'protocol.json'),original_head_lock=digest(scale/'heads/lock.json'),original_selected_report=digest(scale/'heads/test.json'),all_original_head_hashes={k:v['sha256'] for k,v in headlock['heads'].items()},
                  sources={x:digest(out/'code'/x) for x in ['collect.py','analyze.py','register.py']},launcher=digest(out/'launch.sh'),
                  seed_method='SHA256 interpreted as unsigned little-endian first 8 bytes. Original UTF-8 foundation-clock/{window}/{ordinal}; redraw UTF-8 foundation-redraw/v1/{window}/draw-{1|2}/ordinal-{0|1}. Independent per window/draw, same ordinal one noise across the five second queries.',
                  query_offsets=list(spec['query_offsets']),source_action_std=spec['source_action_std'],windows=cases,selections=selections,
                  endpoints=['Exact earliest-argmin agreement with original winner; 1e-7 tie-aware; marginal-chance baseline; ±1 tick.', 'Independent mean gain from freezing original minimum versus fixed eight; ratio to original winner advantage and to independent within-draw headroom.', 'Within-window centered Pearson using pooled 5-way coordinates and mean per-window class; cross-draw preference signal/energy fraction.', 'Average original and one new draw to select a cut; cross-evaluate on other redraw in both directions.', 'Hold all 12 original geometry/free ensemble decisions across six exposure settings fixed. Measure each draw cost, advantage vs fixed8, how the original gain transfers, conditional sign agreement; exact choices do not depend on newly sampled diffusion noise.'],
                  uncertainty='Paired nonparametric bootstrap of ten target tasks (20 windows and both independent repeats inside each cluster), 10,000 draws, lexical earliest tie for argmin. Gain ratio resamples numerator and denominator together.',
                  original_noise_inspection='Original source audit verifies cached 1,200 plans and cost recomputation; zero new motor calls at registration. New inputs, seed pairs and estimators are frozen now.')
    p=out/'registration.json'
    if p.exists():
        prev=json.loads(p.read_text());document['utc']=prev['utc']
        if prev!=document:raise ValueError('Registration changed')
    else:p.write_text(json.dumps(document,indent=2))
    print('sealed',digest(p),len(rows),len(selections),len(allseeds),'seed assignments',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('scale',type=Path);p.add_argument('out',type=Path);args=p.parse_args();register(args.scale,args.out)

