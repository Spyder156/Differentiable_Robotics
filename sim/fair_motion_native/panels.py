"""Write a compact coverage and evidence ledger with science, qualification and reused controls counted separately."""
import argparse
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import json
import time

from audit import write


def cohort(root):
    spec=json.loads((root/'protocol.json').read_text());cov=json.loads((root/'coverage.json').read_text());six=cov['qualification_cases'];all80=spec['final']['cases'];stress=spec['stress']['cases'];base16=[c for c in all80 if c['task']in(0,4)]
    result={}
    def reg(path,model,seed,clock,items):
        key=f'{path}/trials/{model}_{seed}_{clock}';result.setdefault(key,set()).update(c['id']for c in items)
    def seeds(path,ms,sd,clock,items):
        for m in ms:
            for s in sd:reg(path,m,s,clock,items)
    modes=spec['final']['models'];se=[11,22,33]
    for n in [600,2400,9600]:seeds(f'qualification/{n}',modes,se,'live',six)
    for n in [600,2400]:seeds(f'final/{n}',modes,[11],'live',all80)
    for m in modes:
        for s in se:
            for c in spec['final']['schedules'][m]:reg('final/9600',m,s,c,all80)
            for c in spec['stress']['schedules'][m]:reg('stress/9600',m,s,c,stress)
    for m in ('turn','direct'):
        reg('final/9600',m,11,'source_mean',all80);reg('final/9600',m,11,'source_shuffle',base16)
    for m in spec['pilot']['models']:
        for c in ('live','donor'):reg('pilot',m,11,c,spec['pilot']['cases'])
    for c in ('at6','at10'):reg('pilot',spec['pilot']['models'][0],11,c,spec['pilot']['cases'])
    for m in ('magnitude','magnitude_stop'):
        reg('literal/qualification/9600',m,11,'live',six)
        for c in ('live','donor','at10'):reg('literal/final/9600',m,11,c,base16)
    for m in ('fixed','direct','turn'):
        reg('intact/qualification/2400',m,11,'live',six);reg('intact/final/2400',m,11,'live',all80);reg('intact/stress/2400',m,11,'live',stress)
        if m!='fixed':
            reg('intact/final/2400',m,11,'donor',all80);reg('intact/final/2400',m,11,'at10',base16);reg('intact/stress/2400',m,11,'donor',stress)
        reg('bridge/qualification/2400',m,11,'live',six);reg('bridge/final/2400',m,11,'live',base16)
        check=[dict(c,id=c['id'].replace('_i07_','_i26_'))for c in six];reg('native_rate/source_check/9600',m,11,'live',check)
    reg('stress/9600','turn',11,'opposite',stress)
    for m,c in [('turn','live'),('direct','live'),('turn','donor')]:reg('native_rate/final/9600',m,11,c,all80)
    if (root/'shift_rate_protocol.json').exists():
        for m,c in [('direct','live'),('turn','live'),('turn','donor'),('turn','opposite')]:
            reg('native_rate/stress/9600',m,11,c,stress)
    if (root/'cost_confirmation.json').exists():
        subjects=json.loads((root/'cost_confirmation.json').read_text())['cases']
        for m,c in [('fixed','live'),('direct','live'),('turn','live'),('turn','donor')]:reg('rate_replication/final/9600',m,11,c,subjects)
    if (root/'reserve/weights_lock.json').is_file():
        extra=json.loads((root/'reserve/weights_lock.json').read_text())['case_rows']
        for m,c in [('fixed','live'),('direct','live'),('turn','live'),('turn','donor')]:reg('reserve/final/2400',m,11,c,extra)
    return result


def status(root):
    enrolled=cohort(root);rows={};groups={};total=0;newest=0;now=time.time();recent=[]
    for group,expected in enrolled.items():
        seen={p.stem for p in (root/group).glob('*.npz')};assert seen<=expected,(group,seen-expected)
        stage=group.split('/trials/')[0];q=groups.setdefault(stage,dict(completed=0,registered=0));q['completed']+=len(seen);q['registered']+=len(expected)
        rows[group]=dict(completed=len(seen),registered=len(expected),missing=sorted(expected-seen));total+=len(seen)
    studies=Counter();control_rate=Counter()
    for log in root.glob('*.log'):
        if log.stem not in ('native_rate','free','intact','literal','reserve','bridge','opposite'):continue
        common=0;dates=[]
        for line in log.read_text(errors='replace').splitlines()[-1500:]:
            bits=line.split()
            if len(bits)<5 or 'trials' in bits[0]:continue
            f=root/bits[0]/'trials'/bits[1]/(bits[2]+'.npz')
            if not f.is_file():continue
            dt=f.stat().st_mtime
            if now-dt<600:common+=1;dates.append(dt)
        if dates:
            studies[log.stem]=dict(last_10_minutes=common,latest_utc=datetime.fromtimestamp(max(dates),timezone.utc).isoformat())
    report=dict(updated_utc=datetime.now(timezone.utc).isoformat(),completed_registered=total,registered=sum(len(e)for e in enrolled.values()),
                notes='Original stages, prospective supplemental stages and optional extensions listed separately. Scalar search source runs are data-dependent and counted in progress.json. Unreleased reserve has no execution. No aliased reference tapes count as new physical episodes.',
                coverage=groups,throughput=studies,arms=rows)
    write(root/'coverage_status.json',report)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--print',action='store_true');a=p.parse_args();r=status(a.root)
    if a.print:print(json.dumps({k:r[k]for k in ('completed_registered','registered','coverage','throughput')},indent=2))
