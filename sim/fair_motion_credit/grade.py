"""Score true fork endpoints with instruction-paired uncertainty and both complete and enrolled support."""
import hashlib
import json
import numpy as np
from protocol import ROOT,digest,record


def interval(delta,labels):
    labels,ix=np.unique(labels,return_inverse=True);n=len(labels)
    if not n:return None
    total=np.bincount(ix,weights=delta);counts=np.bincount(ix)
    draw=np.random.default_rng(64801).integers(0,n,(5000,n))
    return (100*np.quantile(total[draw].sum(1)/counts[draw].sum(1),[.025,.975])).tolist()


def score(rows,choices):
    groups={k:[] for k in ('eligible','all','familiar','long','uniform','disagreement','pulse')}
    for r in rows:
        if not r['exact']:continue
        if r['eligible']:
            groups['eligible'].append(r)
        groups['all'].append(r);groups[r['stratum']].append(r);groups['long' if r['suite']=='10' else 'familiar'].append(r)
    results={}
    for k,rs in groups.items():
        if not rs:continue
        choice=np.array([choices.get(r['id'],False) for r in rs],bool)
        goals=np.array([r['goals'] for r in rs]);now,later=goals.T
        chosen=np.where(choice,now,later);delta=chosen-later
        calls=np.asarray([r['calls'] for r in rs]);steps=np.array([r['steps'] for r in rs])
        label=[f"{r['suite']}/{r['task']}" for r in rs];ix=np.arange(len(rs))
        results[k]=dict(rows=len(rs),instructions=len(set(label)),goals=int(chosen.sum()),earlier=int(now.sum()),delayed=int(later.sum()),
            upper=int(goals.max(1).sum()),informative=int((now!=later).sum()),picked_earlier=int(choice.sum()),gains=int((delta>0).sum()),
            losses=int((delta<0).sum()),difference_pp=100*float(delta.mean()),difference_pp_interval=interval(delta,label),
            queries=int(calls[ix,(~choice).astype(int)].sum()),controls=int(steps[ix,(~choice).astype(int)].sum()))
    unknown=[r for r in rows if not r['exact']]
    if 'all' in results:
        known=results['all']['goals'];results['enrolled_bounds']=dict(enrolled=len(rows),strict_pair_or_common_goal=len(rows)-len(unknown),
            unknown_decision=len(unknown),known_successes=known,low=known+sum(min(r['goals'])for r in unknown),
            high=known+sum(max(r['goals'])for r in unknown),unknown_with_equal_endpoints=sum(len(set(r['goals']))==1 for r in unknown),
            interpretation='Bounds over the two observed marginal futures for mismatched pairs. They make no same-state causal assumption on those cases.')
    return results


def sensor_dependence(locked,rows):
    by_id={r['id']:r for r in rows};ids=locked['ids']
    out={}
    for name,head in locked['methods'].items():
        for key,values in head.get('matched_swaps',{}).items():
            kept=[i for i,v in enumerate(values) if v is not None]
            if not kept:continue
            actual=np.asarray(head['scores'])[kept];donated=np.array([values[i] for i in kept])
            labels=[by_id[ids[i]]['scene'].rsplit('_i',1)[0] for i in kept];threshold=head['threshold']
            outcomes=np.asarray([by_id[ids[i]]['goals'] for i in kept]);ix=np.arange(len(kept))
            origin=actual>threshold;donor=donated>threshold
            n=int(origin.sum())
            ranked=sorted(range(len(kept)),key=lambda j:(-donated[j],ids[kept[j]]))
            same=np.zeros(len(kept),bool);same[ranked[:n]]=True
            val=lambda a:outcomes[ix,(~a).astype(int)]
            ages=[abs((by_id[ids[i]]['fork']-by_id[ids[i]]['origin'])-(by_id[locked['sensor_only_donors'][i]]['fork']-by_id[locked['sensor_only_donors'][i]]['origin'])) for i in kept]
            diff=val(origin)-val(donor);matched=val(origin)-val(same)
            out[name+'/'+key]=dict(n=len(kept),instructions=len(set(labels)),score_change=float(np.mean(np.abs(actual-donated))),
                age_median=float(np.median(ages)),age_max=int(max(ages)),decision_changes=int((origin!=donor).sum()),
                raw_calls=int(origin.sum()),donated_calls=int(donor.sum()),goals_raw=int(val(origin).sum()),goals_donated=int(val(donor).sum()),
                loss_interval=interval(diff,labels),equal_count_goals_donated=int(val(same).sum()),equal_count_loss_interval=interval(matched,labels))
    return out

def grade():
    source=json.loads((ROOT/'source/release/cases.json').read_text())
    rows=json.loads((ROOT/'heldout/release/cases.json').read_text())
    d=json.loads((ROOT/'models/decisions.json').read_text())
    assert set(d['ids'])=={r['id'] for r in rows if r['eligible']}
    assert not ({s['scene'] for s in source}&{r['scene'] for r in rows})
    rules={'always_now':dict.fromkeys(d['ids'],True),'always_defer':{}}
    for name,stats in d['methods'].items():
        for key in ('at_zero','at_rate'):
            chosen=dict(zip(d['ids'],stats[key]));rules[name+'/'+key]=chosen
            if key=='at_rate':
                order=sorted(d['ids'],key=lambda c:hashlib.sha256(('native-return-matched-budget/'+name+'/'+c).encode()).hexdigest())
                rules[name+'/hash_same_count']={i:True for i in order[:sum(chosen.values())]}
    for alias,h in d.get('unselected_full_update',{}).items():
        n=alias.removesuffix('.final240')
        count=sum(rules[n+'/at_rate'].values())
        order=sorted(range(len(d['ids'])),key=lambda j:(-h['scores'][j],d['ids'][j]))
        rules[alias+'/at_zero']=dict(zip(d['ids'],h['at_zero']))
        rules[alias+'/same_count_as_selected']={d['ids'][i]:True for i in order[:count]}
    full=ROOT/'fullstep/models'
    if (full/'decision_lock.json').exists():
        assert digest(full/'decisions.json')==json.loads((full/'decision_lock.json').read_text())['choices']
        calibrated=json.loads((full/'decisions.json').read_text());assert calibrated['ids']==d['ids']
        for name,h in calibrated['models'].items():rules[name+'/source_calibrated']=dict(zip(d['ids'],h['choice']))
    choices={m:score(rows,v) for m,v in rules.items()}
    comps={}
    for seed in (11,22,33):
        for kind in ('unified_binary','joint_binary','joint_speed','readout_binary'):
            for k in ('at_zero','at_rate'):
                a=rules[f'{kind}_turn_{seed}/{k}'];b=rules[f'{kind}_direct_{seed}/{k}']
                res={}
                for group,used in [('all',[r for r in rows if r['exact']]),('long',[r for r in rows if r['exact'] and r['suite']=='10'])]:
                    val=[r['goals'][int(not a.get(r['id'],False))]-r['goals'][int(not b.get(r['id'],False))] for r in used]
                    res[group]=dict(n=len(used),gains=val.count(1),losses=val.count(-1),difference_pp=100*float(np.mean(val)),
                        interval=interval(val,[f"{r['suite']}/{r['task']}" for r in used]))
                comps[f'{kind}_{seed}/{k}']=res
    record(ROOT/'heldout/grade.json',dict(enrolled=len(rows),strict_sensored=len(d['ids']),exact=sum(r['exact'] for r in rows),
        test_release=digest(ROOT/'heldout/release/verified.json'),decisions=digest(ROOT/'models/decision_lock.json'),scores=choices,comparisons=comps,matched_sensor_swaps=sensor_dependence(d,rows)))
if __name__=='__main__':grade()
