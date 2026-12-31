"""Independent-dose and policy-iteration estimates from fully matched simulator states."""
import json
from collections import defaultdict
import numpy as np
from audit import check,comparison
from extensions import EXT,cohort
from register import ROOT,seal,sha


def reports(stages=('donor','on_test'), filename='report.json'):
    primary=json.loads((ROOT/'primary_native.json').read_text())['rows']
    nominal={r['id']:r for r in primary if r['arm']=='fixed-weighted11'}
    tapes=json.loads((EXT/'tapes.json').read_text())
    output={}
    for stage in stages:
        base=EXT/stage;record=json.loads((base/'collected.json').read_text());assert record['transport']==sha(base/'transport.jsonl')
        rows=[];mismatch=[];lookup=defaultdict(dict);applied=[]
        for p in sorted((base/'branches').glob('*.npz')):
            r=check(p,record['lock']);rows.append(r);lookup[r['arm']][r['id']]=r
            if stage=='donor':
                with np.load(p)as z:
                    other=46 if r['layout']==38 else 38
                    key=f'{r["suite"]}_t{r["task"]:02d}_i{other:02d}';assert key==str(z['source'])
                    tape=tapes[key]['tape'];choice=z['choice'][z['offer']].tolist()
                    assert all(v==tape[i%len(tape)]for i,v in enumerate(choice))
                    actual_path=ROOT/'learned/branches'/(r['id']+'_fixed-weighted11.npz')
                    with np.load(actual_path) as live:
                        x=np.flatnonzero(z['offer']);y=np.flatnonzero(live['offer']);n=min(len(x),len(y))
                        assert np.array_equal(x[:n],y[:n])
                        differing=np.flatnonzero(np.asarray(choice[:n])!=live['choice'][y[:n]])
                        j=int(differing[0])if len(differing)else -1
                        fork=int(x[j])if j>=0 else min(int(z['steps']),int(live['steps']))
                        before={k:np.array_equal(z[k][:fork+(k!='a')],live[k][:fork+(k!='a')])
                                for k in ('a','q','front_hash','wrist_hash')}
                        at4=min(fork+4,min(int(z['steps']),int(live['steps'])))
                        distance_mm=float(1000*np.linalg.norm(live['q'][at4,:3]-z['q'][at4,:3]))
                        applied.append(dict(id=r['id'],donor=key,received=len(choice),source_length=len(tape),
                                replayed=int(len(choice)>len(tape)),common_offers=n,differing_offers=len(differing),
                                first_different_ordinal=j,first_different_tick=fork if j>=0 else None,matching_prior=before,
                                next_four_hand_difference_mm=distance_mm if j>=0 else None,
                                live_non_normal=int(np.sum(live['choice']>0)),donor_non_normal=int(np.sum(z['choice']>0))))
        assert record['count']==len(rows)
        if stage=='donor':lookup['live']=nominal;contrasts=[('live','donated')]
        else:contrasts=[('coverage_refit','nominal_refit'),('coverage_refit','original'),('nominal_refit','original')]
        out={}
        for a,b in contrasts:
            keys=sorted(lookup[a]);assert keys==sorted(lookup[b])
            for i in keys:
                d=[k for k in ('initial','q0_hash','front0','wrist0')if lookup[a][i][k]!=lookup[b][i][k]]
                if d:mismatch.append(dict(case=i,arm=a,against=b,fields=d))
            for kind in ('all','familiar','long','held_instruction'):
                ids=[i for i in keys if kind=='all' or (kind=='familiar' and lookup[a][i]['suite']!='10')or
                    (kind=='long'and lookup[a][i]['suite']=='10')or(kind=='held_instruction'and lookup[a][i]['suite']!='10'and lookup[a][i]['task']>=6)]
                out[f'{a}__{b}__{kind}']=comparison([lookup[a][i]for i in ids],[lookup[b][i]for i in ids])
        output[stage]=dict(comparisons=out,reset_mismatches=mismatch,rows=rows,donor_pairs=applied)
    seal(EXT/filename,output)

if __name__=='__main__':reports()
