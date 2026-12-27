"""Rank realized endpoints from other visual goals at a common start (offline diagnostic)."""
from pathlib import Path
import argparse
import json
import numpy as np
from protocol import ARMS, FAMILIES, save, sha
from report import clustered, jaw

MODES = ('raw_euclidean','raw_metric','straight_euclidean','straight_metric')


def register(root):
    geometry = root/'geometry'
    spec = dict(
        parent=sha(geometry/'protocol.json'), source=sha(Path(__file__)),
        design='Use the eight prior-registered camera diagnostic histories. For each of five goals, build a candidate library from all nonoracle policies executed for the OTHER four goals in the same history. Deduplicate four-command sequences. Sort by command tuple to break ties. No goal-specific selection of histories or candidates.',
        outcomes='Use every common candidate for all four frozen camera distances. Report joint 5 mm hits, coordinate errors, physically accessible hits, chance under uniform candidate selection and the camera-blind mean. Physical oracle prioritizes a joint 5 mm hit, then the smallest norm of hand and finger endpoint errors. Compare with the actually deployed controller on that goal and the best accessible endpoint.',
        scope='Looking at all candidate endpoint images is privileged hindsight. This comparison diagnoses recognition versus coverage conditional on these measured paths. It does not measure a deployable policy or isolate errors of a learned dynamics model.')
    f=geometry/'endpoint_protocol.json'
    if f.exists():
        assert json.loads(f.read_text())==spec
    else:
        save(f,spec)


def run(root):
    geometry=root/'geometry'
    register(root)
    cases={c['key']:c for c in json.loads((root/'protocol.json').read_text())['cases']}
    camera_index=json.loads((geometry/'index.json').read_text())
    inputs={}
    with np.load(geometry/'encoding.npz') as camera,np.load(root/'forward.npz') as forward:
        ids=camera['ids'].tolist()
        for m in MODES:
            values=camera[m.split('_')[0]]
            w=forward[m+'_w']
            inputs[m]=dict(zip(ids,values@w if w.size else values))
    rows=[]
    for name,index in camera_index.items():
        case=cases[name]
        with np.load(root/'native'/(name+'.npz')) as data:
            actions=data['actions']
            ends=data['q'][:,:,-1]
            targets=data['goal_q'][:,-1]
            for goal,family in enumerate(FAMILIES):
                paths={}
                for donor in range(len(FAMILIES)):
                    if donor==goal:
                        continue
                    for arm,method in enumerate(ARMS):
                        if method=='oracle':
                            continue
                        commands=tuple(actions[donor,arm].tolist())
                        key=index['rows'][donor][arm][-1]
                        state=ends[donor,arm]
                        if commands in paths:
                            old_key,old_state=paths[commands]
                            assert old_key==key and np.array_equal(old_state,state)
                        paths[commands]=(key,state)
                commands=sorted(paths)
                frame_ids=[paths[c][0] for c in commands]
                q=np.stack([paths[c][1] for c in commands]); tgt=targets[goal]
                ee=1000*np.linalg.norm(q[:,:3]-tgt[:3],axis=1);ap=1000*np.abs(jaw(q)-jaw(tgt))
                hit=(ee<=5)&(ap<=5)
                winner=int(np.lexsort((np.arange(len(q)),np.hypot(ee,ap),~hit))[0])
                def endpoint(i):
                    return dict(hit=int(hit[i]),ee_mm=float(ee[i]),jaw_mm=float(ap[i]),commands=list(commands[i]))
                entry=dict(suite=case['suite'],task=case['task'],case=name,family=family,candidates=len(q),hits_available=int(hit.sum()),
                           physical_oracle=endpoint(winner),uniform=dict(hit=float(hit.mean()),ee_mm=float(ee.mean()),jaw_mm=float(ap.mean())))
                for m in MODES:
                    z=inputs[m];g=z[index['goals'][goal]];v=np.stack([z[k] for k in frame_ids])
                    chosen=int(np.argmin(np.linalg.norm(v-g,axis=1)))
                    entry[m]=endpoint(chosen)
                    qa=ends[goal,ARMS.index(m)]
                    entry[m]['live_hit']=int(1000*np.linalg.norm(qa[:3]-tgt[:3])<=5 and 1000*abs(jaw(qa)-jaw(tgt))<=5)
                rows.append(entry)
    result={}
    for m in (*MODES,'uniform','physical_oracle'):
        result[m]={k:clustered([r[m][k] for r in rows],rows)for k in ('hit','ee_mm','jaw_mm')}
    paired={}
    for rep in ('raw','straight'):
        paired[rep]={k:clustered([r[rep+'_metric'][k]-r[rep+'_euclidean'][k] for r in rows],rows)for k in ('hit','ee_mm','jaw_mm')}
    save(geometry/'endpoint_ranking.json',dict(goals=len(rows),candidate_sets_with_a_hit=sum(r['hits_available']>0 for r in rows),
        available_paths_range=[min(r['candidates'] for r in rows),max(r['candidates'] for r in rows)],scores=result,paired=paired,rows=rows))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['register','score']);p.add_argument('root',type=Path);a=p.parse_args()
    (register if a.mode=='register' else run)(a.root)
