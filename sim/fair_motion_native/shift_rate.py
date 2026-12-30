"""Apply already frozen source-budget clocks to the measured target displacements."""
import argparse
import hashlib
import json
from pathlib import Path


TREATMENTS=(('direct','live'),('turn','live'),('turn','donor'),('turn','opposite'))


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def seal(root,output):
    source=root/'native_rate/threshold_lock.json'
    thresholds=json.loads(source.read_text())
    original=root/'protocol.json'
    cases=json.loads(original.read_text())['stress']['cases']
    assert len(cases)==24 and len({(c['suite'],c['task']) for c in cases})==6
    assert {(c['init'],c['dy']) for c in cases}=={(i,dy)for i in (18,34)for dy in (-.03,.03)}
    configs=json.loads((root.parent/'models/family_11_9600.json').read_text())
    record=dict(scope='Exploratory scope chosen after inspection of the original uncalibrated displacement panel and independent physically calibrated nominal panel. All 24 prior task/layout/direction starts are enrolled, no new fitting. Run only after all originally enrolled panels including the 9/39 and 13/47 confirmatory controls are complete and sufficient time remains.',
                cases=cases,treatments=TREATMENTS,case_registry=sha(original),native_rate_source=sha(source),
                family=thresholds['family'],source_recheck=sha(root/'native_rate/source_check.json'),
                weights={m:configs['models'][m] for m in ('direct','turn')},
                thresholds={m:thresholds['actors'][m]['selected_threshold'] for m in ('direct','turn')},
                implementation=sha(Path(__file__)),motor_runtime=sha(Path(__file__).with_name('native_rate.py')),
                estimands='All official native goals; held target >25 mm; paid queries per 100 applied controls; same signed motor live versus donor on same-sign other layout or opposite-sign same layout. Report strict reset and prefix through first different time, actual +/-30 mm displacement, verified first changed camera and donor support horizon. Reuse original fixed motor as an explicitly external comparator.')
    data=json.dumps(record,sort_keys=True,indent=2)+'\n'
    if output.exists():
        assert output.read_text()==data
    else:
        output.write_text(data)


def run(args):
    import torch
    import native_rate
    from availability import capacity
    from runner import read_tape
    root=args.root
    lock=root/'shift_rate_protocol.json'
    spec=json.loads(lock.read_text())
    assert spec['implementation']==sha(Path(__file__)) and spec['motor_runtime']==sha(root/'code/native_rate.py')
    assert spec['case_registry']==sha(root/'protocol.json') and spec['family']==sha(root/'models/family_11_9600.json')
    assert spec['native_rate_source']==sha(root/'native_rate/threshold_lock.json')
    assert spec['source_recheck']==sha(root/'native_rate/source_check.json')
    assert spec['treatments']==[list(v)for v in TREATMENTS]
    def donor(group,tag,case,clock):
        if clock!='opposite':
            return read_tape(group,tag,case,clock)
        prefix,side=case['id'].rsplit('_',1)
        counterpart=prefix+{'ypos':'_yneg','yneg':'_ypos'}[side]
        result=read_tape(group,tag,dict(case,donor=counterpart),'donor')
        assert result['id']==counterpart
        return result
    native_rate.read_tape=donor
    if not capacity(2_500_000_000+800_000_000*args.width,args.until,1_700_000_000):
        return
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    native=native_rate.Native(args)
    try:
        native.protocol=sha(lock)
        native.code=spec['implementation']
        for mode,clock in TREATMENTS:
            assert spec['weights'][mode]==native.family['models'][mode]
            native.panel('native_rate/stress/9600',mode,clock,spec['thresholds'][mode],spec['cases'])
    finally:
        native.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seal',action='store_true')
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path)
    p.add_argument('--name')
    p.add_argument('--study')
    for arg in ('width','port','until'):
        p.add_argument('--'+arg,type=int)
    args=p.parse_args()
    seal(args.root,args.out) if args.seal else run(args)
