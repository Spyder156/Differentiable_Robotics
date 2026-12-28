"""Run free cadence release and GeoAAC controls with the exact matched flow noise."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def register(folder,foundation):
    a=json.loads((foundation/'live_protocol.json').read_text())
    b=json.loads((folder/'protocol.json').read_text())
    roster=[r for r in a['roster'] if r['suite']=='10']+b['roster']
    assert len(roster)==50
    spec=dict(roster=roster,modes=['release10','natural_geo'],motor='Same released LIBERO policy, horizon ten and ten flow integration steps. Matched public reset and identical noise keyed by case and plan-call ordinal.',
        cadence='Release10 executes all ten rows before requesting again. Natural GeoAAC uses its returned interval on each call without the common two-per-twelve budget. These references have different query counts.',
        analysis='Fresh benchmark with no tunable parameter. Report completed tasks, elapsed controls and calls per 100 controls for all arms. Compare paired success vs adaptive_geometry and medium oriented_geometry. Exact first plan, images, robot state and native reset must agree.')
    (folder/'natural_protocol.json').write_text(json.dumps(spec,indent=2))


def run(folder,sim,conn):
    from natural import case_name,digest,infer,seed_at
    from forks import op,emit
    spec=json.loads((folder/'natural_protocol.json').read_text());out=folder/'natural';out.mkdir(exist_ok=True)
    for case in spec['roster']:
        for mode in spec['modes']:
            f=out/(case_name(case)+'_'+mode+'.npz')
            if f.is_file():continue
            obs=sim.fresh_reset(case['suite'],case['task'],case['init'])
            initial=sim.fingerprint();frame=digest(obs);cuts=[];plans=[];widths=[];q=[];actions=[];images=[];wrists=[];ticks=[];pending=0
            for t in range(obs['max_steps']):
                if t==pending:
                    result=infer(conn,obs,seed_at(case,len(cuts),'live'))
                    span=10 if mode=='release10' else result['k']
                    cuts.append(t);widths.append(span);plans.append(result['plan']);pending=t+span
                if t%8==0 or t==cuts[-1]:
                    ticks.append(t);images.append(obs['img'][::2,::2].copy());wrists.append(obs['wrist'][::2,::2].copy())
                u=plans[-1][t-cuts[-1]].copy();actions.append(u);q.append(obs['state']);obs.update(sim.step(u))
                if obs['done']:break
            n=len(q);ticks.append(n);images.append(obs['img'][::2,::2].copy());wrists.append(obs['wrist'][::2,::2].copy())
            comp=op(sim,'finished_components')
            emit(f,**case,condition='clean',mode=mode,instruction=obs['task'],initial=initial,frame=frame,success=bool(obs['success']),steps=n,
                onset=-1,cuts=cuts,plans=plans,action=actions,q=q,choices=widths,decision_time=cuts,score=[],turn=[],rgb=images,wrist=wrists,
                frames=ticks,clauses=json.dumps(comp['labels']),history=np.asarray(comp['history'],dtype=bool))
            print(f.stem,bool(obs['success']),n,len(cuts),flush=True)

    if (folder/'ordinary/protocol.json').exists():
        import field
        from ordinary_report import manifest,verify
        import time
        extra=folder/'ordinary'
        while (extra/'parallel.active').exists() and not (extra/'parallel.complete').exists() and not (extra/'parallel.failed').exists():
            time.sleep(10)
        if not (extra/'parallel.complete').exists():
            field.run(folder,sim,conn)
        verify(folder/'ordinary')
        manifest(folder/'ordinary')


def audit(folder,foundation):
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'continuity_foundation'))
    from report import bootstrap
    protocol=json.loads((folder/'natural_protocol.json').read_text());rows=[];hashes={}
    for c in protocol['roster']:
        case=f"{c['suite']}_t{c['task']:02}_i{c['init']:02}";med=c['suite']=='90';source=folder if med else foundation
        group=['fixed6','geo','adaptive_geometry','trained_direct']+(['oriented_geometry'] if med else [])
        refs={}
        for m in group+protocol['modes']:
            p=source/'live'/(case+'_clean_'+m+'.npz') if m in group else folder/'natural'/(case+'_'+m+'.npz')
            with np.load(p) as z:
                if m in protocol['modes']:
                    hashes[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
                    ix=np.arange(len(z['q']));cuts=z['cuts'];idx=np.searchsorted(cuts,ix,side='right')-1
                    assert np.array_equal(z['plans'][idx,ix-cuts[idx]],z['action'])
                    assert np.array_equal(np.diff(cuts),z['choices'][:-1]) and bool(z['history'][-1].all())==bool(z['success'])
                    assert (z['choices']>=1).all() and (z['choices']<=10).all() and (m!='release10' or (z['choices']==10).all())
                state=(str(z['initial']),str(z['frame']),z['plans'][0].tobytes())
                if refs:assert state==next(iter(refs.values())),(case,m)
                refs[m]=state
                rows.append(dict(case=case,suite=c['suite'],task=c['task'],init=c['init'],mode=m,success=int(z['success']),controls=int(z['steps']),calls=len(z['cuts'])))
    summary={}
    for suite in ['10','90']:
        rr=[r for r in rows if r['suite']==suite];modes=sorted(set(r['mode'] for r in rr));stats={};pair={}
        for m in modes:
            sub=[r for r in rr if r['mode']==m];calls=sum(r['calls'] for r in sub);controls=sum(r['controls'] for r in sub)
            stats[m]=dict(solves=sum(r['success'] for r in sub),N=len(sub),calls=calls,controls=controls,calls_per100=100*calls/controls)
        for a in ['adaptive_geometry']+(['oriented_geometry'] if suite=='90' else []):
            for b in protocol['modes']:
                sa=[r for r in rr if r['mode']==a];sb=[r for r in rr if r['mode']==b]
                assert [r['case'] for r in sa]==[r['case'] for r in sb]
                d=np.array([u['success']-v['success'] for u,v in zip(sa,sb)])
                pair[a+' vs '+b]=dict(a_only=int((d>0).sum()),b_only=int((d<0).sum()),delta=bootstrap(d,[r['task'] for r in sa]))
        summary[suite]=dict(stats=stats,paired=pair)
    (folder/'natural_results.json').write_text(json.dumps(summary,indent=2));(folder/'natural_verified.json').write_text(json.dumps(hashes,indent=2))
    with (folder/'natural_trials.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print({s:{m:o['solves'] for m,o in v['stats'].items()} for s,v in summary.items()})


if __name__=='__main__':
    import sys
    {'register':register,'audit':audit}[sys.argv[1]](*map(Path,sys.argv[2:]))
