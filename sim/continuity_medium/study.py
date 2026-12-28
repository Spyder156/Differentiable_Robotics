"""Evaluate locked clocks on LIBERO-90 tasks of intermediate historical difficulty."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

MODES = ['fixed6', 'geo', 'adaptive_geometry', 'trained_direct', 'utility_geometry', 'utility_direct']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def register(folder, screen, foundation):
    grouped = defaultdict(list)
    for path in sorted(screen.glob('*.npz')):
        with np.load(path) as sample:
            assert str(sample['mode']) == 'fixed8' and str(sample['suite']) == '90'
            grouped[int(sample['task'])].append((int(sample['init']), int(sample['success']), str(sample['instruction'])))
    roster = []
    instructions = []
    for task, trials in sorted(grouped.items()):
        assert sorted(v[0] for v in trials) == [11, 31]
        if sum(v[1] for v in trials) == 1:
            assert trials[0][2] == trials[1][2]
            instructions.append(dict(task=task, instruction=trials[0][2]))
            roster.extend(dict(suite='90', task=task, init=i) for i in (7,28))
    folder.mkdir(exist_ok=True, parents=True)
    source = json.loads((foundation/'protocol.json').read_text())
    source.update(roster=roster, instructions=instructions, modes=MODES, screen_cases=sum(map(len,grouped.values())),
                  selection='Every screened task solved on exactly one of two historical fixed8 initializations. All fresh trials use native unperturbed state. Same release, equal calls per complete 12 controls. No tuning.',
                  frozen={f:sha(foundation/f) for f in ['fit_lock.json','utility_fit.json']})
    assert len(roster)==20
    (folder/'protocol.json').write_text(json.dumps(source, indent=2))


def rollout(folder, foundation, socket):
    import torch
    from multiprocessing.connection import Client
    from native import execute
    from reader import Reader
    from natural import Sim, case_name
    torch.set_num_threads(2)
    spec=json.loads((folder/'protocol.json').read_text())
    assert all(sha(foundation/k)==v for k,v in spec['frozen'].items())
    reader=Reader(foundation)
    if (folder/'oriented_protocol.json').is_file():
        import oriented
        oriented.install(reader,folder,foundation)
        spec['modes'].append('oriented_geometry')
        if (folder/'direction_fit.json').is_file():
            import direction_control
            direction_control.install(reader,folder)
            spec['modes'].append('oriented_unsigned_control')
    with np.load(folder/'new_language.npz') as z:
        sentences=list(z['sentences'])
        assert sentences==[r['instruction'] for r in spec['instructions']]
        words=np.stack([row[mask].mean(0) for row,mask in zip(z['tokens'],z['mask'])])
        for i,s in enumerate(sentences):
            key=reader.camera.clean(s)
            if key in reader.camera.ids:
                assert np.allclose(reader.camera.words[reader.camera.ids[key]],words[i],atol=.005)
            else:
                reader.camera.ids[key]=len(reader.camera.words)
                reader.camera.words=np.concatenate([reader.camera.words,words[i:i+1]])
    sim=Sim(port=22743,server=str(foundation/'code/components_server.py'),log=str(folder/'sim.log'))
    out=folder/'live';out.mkdir(exist_ok=True)
    try:
        with Client(socket,family='AF_UNIX') as conn:
            for case in spec['roster']:
                for mode in spec['modes']:
                    path=out/(case_name(case)+'_clean_'+mode+'.npz')
                    execute(path,case,'clean',mode,sim,conn,reader)
            (folder/'budgeted.complete').write_text('All registered equal-budget arms complete.')
            if (folder/'natural_protocol.json').exists():
                import natural_baselines
                natural_baselines.run(folder,sim,conn)
            conn.send(None)
    finally:
        sim.close()


def audit(folder):
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'continuity_foundation'))
    from report import bootstrap
    spec=json.loads((folder/'protocol.json').read_text())
    if (folder/'oriented_protocol.json').is_file():
        lock=json.loads((folder/'oriented_fit.json').read_text())
        assert lock['protocol']==sha(folder/'oriented_protocol.json')
        assert lock['files']==[sha(f) for f in sorted((folder/'models').glob('*.pt'))]
        spec['modes'].append('oriented_geometry')
    if (folder/'direction_protocol.json').is_file():
        locked=json.loads((folder/'direction_fit.json').read_text())
        assert locked['fit']==sha(folder/'oriented_fit.json') and locked['protocol']==sha(folder/'direction_protocol.json')
        spec['modes'].append('oriented_unsigned_control')
    assert sha(folder/'new_language.npz')==json.loads((folder/'language_parity.json').read_text())['file_sha256']
    assert json.loads((folder/'parity.json').read_text())['command_max_abs']<=.0002
    rows=[];digests={}
    for case in spec['roster']:
        starts=set();name=f"90_t{case['task']:02}_i{case['init']:02}"
        for mode in spec['modes']:
            path=folder/'live'/(name+'_clean_'+mode+'.npz')
            digests[path.name]=sha(path)
            with np.load(path) as z:
                starts.add((str(z['initial']),str(z['frame'])))
                t=np.arange(int(z['steps']));cuts=z['cuts'];index=np.searchsorted(cuts,t,side='right')-1
                assert np.array_equal(z['action'],z['plans'][index,t-cuts[index]])
                assert bool(z['history'][-1].all())==bool(z['success']) and len(z['history'])==len(t)+1
                assert [int(z['task']),int(z['init']),str(z['mode'])]==[case['task'],case['init'],mode]
                assert z['frames'][-1]==len(t) and len(z['frames'])==len(z['rgb'])==len(z['wrist'])
                assert all(sum((cuts>=s)&(cuts<s+12))==2 for s in range(0,len(t)-11,12))
                rows.append(dict(case=name,task=case['task'],instruction=str(z['instruction']),init=case['init'],mode=mode,
                    solved=int(z['success']),calls=len(cuts),controls=len(t),early=sum(z['choices']==2),decisions=len(z['choices'])))
        assert len(starts)==1
    def data(mode):return np.array([r['solved'] for r in rows if r['mode']==mode])
    tasks=[c['task'] for c in spec['roster']]
    summary={}
    for mode in spec['modes']:
        d=data('adaptive_geometry')-data(mode)
        summary[mode]=dict(solved=int(data(mode).sum()),N=len(d),adaptive_only=int((d>0).sum()),compare_only=int((d<0).sum()),delta=bootstrap(d,tasks))
    comparisons={}
    for a in ['oriented_geometry','adaptive_geometry','utility_geometry']:
        if a not in spec['modes']:continue
        for b in spec['modes']:
            if a==b:continue
            delta=data(a)-data(b);same=(data(a)==1)&(data(b)==1)
            ns={k:np.array([r['controls'] for r in rows if r['mode']==k]) for k in [a,b]}
            comparisons[a+' vs '+b]=dict(a_only=int((delta>0).sum()),b_only=int((delta<0).sum()),
                both_solved=int(same.sum()),delta=bootstrap(delta,tasks),
                controls_paired_on_mutual_solves=float((ns[a][same]-ns[b][same]).mean()) if same.any() else None)
    (folder/'paired.json').write_text(json.dumps(comparisons,indent=2))
    with (folder/'trials.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (folder/'results.json').write_text(json.dumps(summary,indent=2))
    (folder/'verified.json').write_text(json.dumps(dict(protocol=sha(folder/'protocol.json'),files=digests),indent=2))
    print([(k,v['solved']) for k,v in summary.items()])


if __name__=='__main__':
    import sys
    mode=sys.argv[1];args=list(map(Path,sys.argv[2:]))
    if mode=='register':register(*args)
    elif mode=='run':rollout(*args[:2],str(args[2]))
    elif mode=='audit':audit(*args)
    else:raise ValueError(mode)
