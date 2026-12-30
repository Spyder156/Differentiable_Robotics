"""Preserve the original training trace and assess its last predeclared update as a secondary readout."""
import difflib
import hashlib
import json
from pathlib import Path

import angle_dispatch as driver
from mirror import BASE,write
from optional import optional_lane


H=BASE/'curvature_credit_240';PRIMARY=BASE/'curvature_credit';REPO=Path(__file__).resolve().parent


def main():
    legacy=json.loads((PRIMARY/'registration.json').read_text());src={k:(PRIMARY/'source'/k).read_bytes()for k in legacy['code']}
    assert all(hashlib.sha256(v).hexdigest()==legacy['code'][k]for k,v in src.items())
    orig=src['angle_return.py'].decode();target='if key>best:best=key;selected=';assert orig.count(target)==1
    modified=orig.replace(target,'if step==240:best=key;selected=');src['angle_return.py']=modified.encode()
    spec=json.loads((PRIMARY/'protocol.json').read_text());spec.update(registration='Exploratory secondary specified after the original source-selected models chose update zero and before we access any of the prospective heldout endpoint goals. The original selected comparison stays primary.',
        source_selection='Use the fixed final 240 source gradient updates for all three seeds along the exact previously registered training trajectories. No test-dependent or validation-dependent change of updates. Each fitted observer has its own independently calibrated source-only threshold. Compare zero/rate predictors, original unadapted observer and direct matched observers where available.',
        outputs='H/fair_motion/curvature_credit_240/{registration.json,models,model_lock.json,heldout/decision_lock.json,report.json}.')
    H.mkdir(exist_ok=True);meta=H/'driver';meta.mkdir(exist_ok=True)
    write(meta/'curvature_credit.json',(json.dumps(spec,indent=2)+'\n').encode());write(meta/'only_selection_change.diff',''.join(difflib.unified_diff(orig.splitlines(True),modified.splitlines(True),'source_selected','final_update')).encode());write(meta/'angle_full_dispatch.py',Path(__file__).read_bytes())
    driver.ROOT=H;driver.REMOTE_DIR='/tmp/fair_motion_angle_return_240';driver.HERE=meta;driver.source_code=lambda:src
    original_run=driver.run
    def protected(stage,files,dest,allowed):
        with optional_lane():original_run(stage,files,dest,allowed)
        if stage=='fit':
            checks={}
            for seed in (11,22,33):
                name=f'angle_{seed}.json';r=json.loads((dest/name).read_text());previous=json.loads((PRIMARY/'models'/name).read_text())
                assert r['selected']==240 and r['schedule']==previous['schedule']
                error=max(abs(i['validation']['expected']-j['validation']['expected'])for i,j in zip(r['history'],previous['history']));assert error<=2.e-6
                checks[str(seed)]=dict(identical_source_draws=r['schedule'],validation_trace_error=error,source_selected_before=previous['selected'],new_fixed_step=240)
            driver.seal(H/'trajectory_parity.json',checks)
    driver.run=protected;driver.main()
    import angle_report
    angle_report.ROOT=H;angle_report.main()


if __name__=='__main__':main()
