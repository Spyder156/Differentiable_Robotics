"""Compare full-rank metrics and measured timebases on their matched deployment starts."""
from pathlib import Path

def calibrated(root,read,summarize,paired):
    def groups(folders,kind):
        return {label:[read(f,kind) for f in sorted(folder.glob('*.npz'))] for label,folder in folders.items()}
    def table(rows,pairs):
        trials={k:summarize(v) for k,v in rows.items() if v}
        contrast={}
        for a,b in pairs:
            match=paired(rows[a],rows[b])
            if match:contrast[a+' vs '+b]=match
        return dict(methods=trials,contrasts=contrast)
    c=root/'clock';j=root/'joint'
    coords=('fp32_whitened','fp32_native','fp32_reliability')
    folders={k:c/'metric_rollout'/k/'prefix_turn' for k in coords}
    folders['fp16_whitened']=c/'active_rollout/all/prefix_turn'
    result={'metric':table(groups(folders,'clock'),[(coords[0],'fp16_whitened'),(coords[1],coords[0]),(coords[2],coords[0])])}
    modes=('prefix_turn','prefix_direct','physical_turn','physical_direct')
    rows=groups({'measured '+m:c/'time_rollout/comparison/measured'/m for m in modes},'clock')
    orig=groups({'nominal '+m:c/'rollout'/m for m in modes},'clock')
    casefile=c/'time_protocol.json'
    if casefile.exists():
        import json
        caseids={(p['suite'],p['task'],p['init'],p['condition']) for p in json.loads(casefile.read_text())['comparison']}
        orig={k:[r for r in v if (r['suite'],r['task'],r['init'],r['cond']) in caseids] for k,v in orig.items()}
    rows.update(orig)
    result['time']=table(rows,[('measured '+m,'nominal '+m) for m in modes]+[('measured prefix_turn','measured prefix_direct'),('measured physical_turn','measured physical_direct')])
    names=['measured prefix_turn','measured prefix_direct','nominal prefix_direct']
    rows=groups({k:c/'time_rollout/new'/Path(*k.split()) for k in names},'clock')
    result['time_new']=table(rows,[(names[0],names[1]),(names[1],names[2])])
    folders={};pairs=[]
    for seed in (11,22,33):
        for mode in ('inertial_turn','duration_draw'):
            name=f'inertial_turn_{seed}_{mode}'
            folders['measured '+name]=j/'seconds/native'/name
            folders['nominal '+name]=j/'native'/name
            pairs.append(('measured '+name,'nominal '+name))
        pairs.append((f'measured inertial_turn_{seed}_inertial_turn',f'measured inertial_turn_{seed}_duration_draw'))
    result['joint_time']=table(groups(folders,'joint'),pairs)
    return result
