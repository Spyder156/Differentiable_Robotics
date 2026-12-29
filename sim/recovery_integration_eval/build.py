"""Build a local-first reader with native camera strips and reproducible numeric evidence."""
import argparse
import json
from pathlib import Path
import shutil
from common import read,save,digest


def run(out):
    here=Path(__file__).resolve().parent
    dest=out/'reader';evidence=dest/'evidence';evidence.mkdir(exist_ok=True,parents=True)
    for filename,alias in [('proprio/protocol.json','proprio-protocol'),('proprio/scores.json','proprio-scores'),('sensitivity/test_scores.json','plan-sensitivity'),('intent_check.json','persistent-verification')]:
        src=out/'analysis'/filename
        if src.is_file():shutil.copyfile(src,evidence/(alias+'.json'))
    for name in ('historical','foundation','protocol'):
        shutil.copyfile(out/'analysis'/(name+'.json'),evidence/(name+'.json'))
    for name in ('public_foundation_release','phase_grid','acquisition_test','source_support','plan_audit_protocol','plan_sensitivity_protocol','grasp_diagnostic_historical','source_rules','native_source','native_test','grasp_diagnostic_source','grasp_diagnostic_test','plan_returns_test','live_native','stale_control'):
        src=out/'analysis'/(name+'.json')
        if src.is_file():shutil.copyfile(src,evidence/src.name)
    locks=['native/protocol.json','native/controls_protocol.json','native/primary_receipt.json','native/final_receipt.json',
           'model/protocol.json','model/source_manifest.json','model/gates/weights_lock.json','model/gates/decision_lock.json',
           'native/intent/protocol.json','native/intent/gates/weights_lock.json',
           'analysis/proprio/protocol.json','analysis/visibility/protocol.json','analysis/visibility/weights_lock.json',
           'analysis/visibility/old90_seal.json','analysis/visibility/fresh54_seal.json',
           'curvature/decision_lock.json','curvature/option/decision_lock.json','transfer/decision_lock.json',
           'handoff/decision_lock.json','handoff/live_protocol.json','handoff/live_summary.json','coverage/protocol.json',
           'coverage_seed22/registration.json','coverage_seed22/weights_lock.json','coverage_teacher/protocol.json']
    locks.extend('model/models/'+family+'_'+str(seed)+'.json' for family in ('ordinary','corrected') for seed in (11,22,33))
    ledger={}
    for filename in locks:
        original=out/filename
        if not original.is_file():continue
        relative=Path('receipts')/filename
        copy=evidence/relative;copy.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(original,copy)
        ledger[filename]={'portable_path':str(relative),'bytes':copy.stat().st_size,'sha256':digest(copy)}
    save(evidence/'provenance.json',ledger)
    addon=out/'model/same_actuator'
    if (addon/'viewer.html').is_file():
        sub=dest/'same-actuator';sub.mkdir(exist_ok=True)
        for name in ('viewer.html','results.json','protocol.json','posthoc_task_clock.json','viewer_receipt.json'):
            src=addon/name
            if src.exists():shutil.copyfile(src,sub/('index.html' if name=='viewer.html' else name))
    more=[family for family in ('mechanism','alignment','regrasp','phase-grid','same-actuator','transfer','visibility','curvature','handoff','coverage-comparison','coverage','coverage_seed22','coverage-teacher','self-tracking','foundation-recovery','persistent-option','turns-source','turns-test') if (dest/family/'index.html').is_file() and (family!='foundation-recovery' or (out/'analysis/public_foundation_release.json').exists())]
    reduced=read(out/'analysis/historical_cases.json')
    for r in reduced:
        for a in r['arms'].values():
            a['film'].pop('grip',None)
    for name in ('option_summary','reference_summary'):
        src=out/'curvature'/(name+'.json')
        if src.exists():shutil.copyfile(src,evidence/('curvature-'+name+'.json'))
    def optional(path):
        return read(path) if path.is_file() else None
    prospective=out/'analysis/native_test.json' 
    trained=out/'analysis/live_native.json'
    trained_data=dict(summary=read(trained),rows=read(out/'analysis/live_cases.json'),figure=(evidence/'learned-motor-native.png').is_file()) if trained.exists() else None
    files={p.name for p in evidence.iterdir() if p.is_file()}
    downloads={name:path for name,path in [('Findings','findings.md'),('Preregistrations and checkpoint receipts','provenance.json'),('Paired fresh outcomes','native_test.json'),('Finger feedback','proprio-scores.json'),('Plan substitutions','plan-sensitivity.json'),('Physical acquisition by case','acquisition_test.json'),('Closed-loop learned ACTs','live_native.json'),('Reissued old-plan control','stale_control.json'),('Persistent option verification','persistent-verification.json')] if path in files}
    dataset=dict(integrated_rrd=(dest/'rollouts/integrated-policy.rrd').is_file(),option_instruction=optional(out/'native/intent/instruction_lookup.json'),option=optional(out/'curvature/option_summary.json'),option_allocation=optional(out/'native/intent/chance_results.json'),public=optional(out/'analysis/public_foundation_release.json'),grid=optional(out/'analysis/phase_grid.json'),downloads=downloads,acquisition=optional(out/'analysis/acquisition_test.json'),alignment=optional(out/'alignment/summary.json'),support=optional(out/'analysis/source_support.json'),proprio=optional(out/'analysis/proprio/scores.json'),grasp=optional(out/'analysis/grasp_diagnostic_test.json'),stale=optional(out/'analysis/stale_control.json'),sensitivity=optional(out/'analysis/sensitivity/test_scores.json'),cases=reduced,more=more,rrd=(dest/'self-tracking/self-tracking.rrd').is_file(),trained=trained_data,foundation_films=read(out/'analysis/foundation_films.json'),historical=read(out/'analysis/historical.json'),foundation=read(out/'analysis/foundation.json'),
                 fresh=dict(summary=read(prospective),rows=read(out/'analysis/native_test_cases.json')) if prospective.exists() else None)
    tmp=dest/'data.partial';tmp.write_text('window.RECOVERY='+json.dumps(dataset,separators=(',',':'),allow_nan=False).replace('</','<\\/')+';\n');tmp.replace(dest/'data.js')
    for src,name in [('reader.html','index.html'),('reader.js','app.js'),('fresh.js','fresh.js'),('learned.js','learned.js'),('evidence.js','evidence.js')]:shutil.copyfile(here/src,dest/name)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);run(p.parse_args().out)
