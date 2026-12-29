"""Build a local-first reader with native camera strips and reproducible numeric evidence."""
import argparse
import json
import os
from pathlib import Path
import shutil
from common import read


def run(out):
    here=Path(__file__).resolve().parent
    dest=out/'reader';evidence=dest/'evidence';evidence.mkdir(exist_ok=True,parents=True)
    for name in ('historical','foundation','protocol'):
        shutil.copyfile(out/'analysis'/(name+'.json'),evidence/(name+'.json'))
    for name in ('plan_audit_protocol','plan_sensitivity_protocol','grasp_diagnostic_historical','source_rules','native_source','native_test','grasp_diagnostic_source','grasp_diagnostic_test','plan_returns_test','live_native','stale_control'):
        src=out/'analysis'/(name+'.json')
        if src.is_file():shutil.copyfile(src,evidence/src.name)
    more=[]
    for family in ('mechanism','self_tracking','foundation'):
        original=out/family/'reader';target=dest/family
        if (original/'index.html').is_file() and original.resolve()!=target.resolve():
            target.mkdir(exist_ok=True)
            for src in original.rglob('*'):
                if not src.is_file() or src.name.endswith(('.part','.partial')):continue
                p=target/src.relative_to(original);p.parent.mkdir(exist_ok=True,parents=True)
                if p.exists() and src.samefile(p):continue
                if p.exists():p.unlink()
                os.link(src,p)
        if (target/'index.html').is_file():more.append(family)
    reduced=read(out/'analysis/historical_cases.json')
    for r in reduced:
        for a in r['arms'].values():
            a['film'].pop('grip',None)
    prospective=out/'analysis/native_test.json'
    trained=out/'analysis/live_native.json'
    trained_data=dict(summary=read(trained),rows=read(out/'analysis/live_cases.json')) if trained.exists() else None
    dataset=dict(cases=reduced,more=more,trained=trained_data,foundation_films=read(out/'analysis/foundation_films.json'),historical=read(out/'analysis/historical.json'),foundation=read(out/'analysis/foundation.json'),
                 fresh=dict(summary=read(prospective),rows=read(out/'analysis/native_test_cases.json')) if prospective.exists() else None)
    tmp=dest/'data.partial';tmp.write_text('window.RECOVERY='+json.dumps(dataset,separators=(',',':'),allow_nan=False).replace('</','<\\/')+';\n');tmp.replace(dest/'data.js')
    for src,name in [('reader.html','index.html'),('reader.js','app.js'),('fresh.js','fresh.js'),('learned.js','learned.js')]:shutil.copyfile(here/src,dest/name)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);run(p.parse_args().out)
