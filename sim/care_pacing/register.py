"""Predeclare matched physical treatments and untouched pacing-test layouts."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

H=Path('/media/raghav/HardDrive1/ActionTokenisation')
ROOT=H/'care_study/pacing'
FORK=H/'care_study/forks'
OLD=H/'fair_motion/credit/mature'
FAMILIAR=('spatial','object','goal')
SCENES=[(s,t) for t in range(10) for s in (*FAMILIAR,'10')]
SEEDS=(11,22,33)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seal(path,record):
    raw=(json.dumps(record,indent=2,sort_keys=True)+'\n').encode()
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        assert path.read_bytes()==raw,path
        return
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix=path.name+'.',delete=False) as f:
        temp=Path(f.name)
        f.write(raw);f.flush();os.fsync(f.fileno())
    try:
        try:os.link(temp,path)
        except FileExistsError:assert path.read_bytes()==raw,path
    finally:temp.unlink()


def cases(group):
    if group=='sentinel': pairs=[('spatial',0,18)]
    elif group=='calibration': pairs=[(s,t,37)for t in (0,3)for s in FAMILIAR]
    else: pairs=[(s,t,i) for i in (38,46) for s,t in SCENES]
    return [dict(id=f'{s}_t{t:02d}_i{i:02d}',suite=s,task=t,layout=i)for s,t,i in pairs]


def arms(group):
    if group=='sentinel': return ['fixed-normal']
    if group=='calibration': return ['fixed-normal','geom-normal','fixed-slow','fixed-hold']
    if group=='reference':return ['fixed-normal','geom-normal']
    if group=='constant':return ['fixed-slow','fixed-hold']
    return [f'{c}-{m}{seed}' for seed in SEEDS for c in ('fixed','geom') for m in ('uniform','weighted')]


def register():
    doc=dict(split={k:cases(k)for k in ('sentinel','calibration','final')},
        groups={k:arms(k)for k in ('sentinel','calibration','reference','constant','learned')},
        motor=sha(H/'fair_motion/models/fixed_11_9600.pt'),geometry=sha(OLD/'fits/true_turn_11.pt'),
        provenance='Motor trained on earlier 1183 familiar short demos. Camera and physical-return turn observer previously trained on robot images/source forks. Here long tasks have no new pacing supervision. Layouts 38 and 46 excluded from fitting, selection, and validation in this study. Historical use in unrelated studies is possible.',
        source='18 familiar instructions, three layouts 4,14,27. Validation layout26. Selection sees no final cases or outcomes.',
        economics='Retain one 20-command plan query at each 20k, plus exactly one at 20k+10 for fixed, or first measured turn-margin>0 at ages5..14, forced at15 for geometry. Every full block strictly two calls, native 20Hz until official success or horizon. Charge all calls on terminal incomplete blocks; log total and per100 controls.',
        care='Each query affords at most one care opportunity, cycling wall age3/4/5 by successive launches. Do not intervene on the same tick as a new plan. Choose normal, half or hold for four actual ticks, then normal from reached fractional phase, or reset phase immediately at new actual query. All arms process identical sensor channels. OCCUPANCY CHANGES under repeated learned interventions; report all no-trigger trials.',
        training='Paired uniform and consequential samplers, three seeds, same sample set/updates/optimizer/initial parameters for each pair. Binary terminal success differences of slow/hold vs same-prefix normal. Consequential over-samples informative source forks; final selection and price by validation task-macro terminal return, ties penalize excess interventions. Actual native deployed at both cadences on same fixed motor; utility base input full96 mixed, tangent change, axis, q, applied command and held plan.',
        estimands='Primary seed11: expected contrast fixed-pace minus fixed-normal and geom-pace minus geom-normal with weighted sampling. Difference in differences and weighted vs uniform over all available complete paired seed rosters. Independent inference unit task identities; paired task-cluster bootstrap; show terminal goals, target bilateral acquisition/lift, proposal calls, pulse dose and held-out source-task coverage. All80 matched starts, first32/canonical split balanced by task if constrained.',
        target_gauge='Task terminal official simulator goal checked against final conjunction of clauses. Manipulator acquisition requires simultaneous target bilateral grasp and >25mm relative rise. Record drawer/nonfree strata separately.')
    seal(ROOT/'protocol.json',doc)
    return doc

if __name__=='__main__':register()
