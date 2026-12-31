"""Maintain the verified local native result tables while the real robot simulations run."""
import json
from pathlib import Path
import time
from attention_rollout_protocol import NATIVE,digest
from attention_rollout_publication import open_allowed,put
from attention_rollout_score import PRIMARY,run_group,comparisons,paired_records
from attention_rollout_audit import run as sensor_audit
from attention_rollout_mechanism import calendars,disturbances,sentinel,fixed8_repeat


def watch():
    for stage in ('fit','validation','test','disturbed'):
        sensor_audit(stage)
    sentinel()
    if not open_allowed('test'):return False
    for s in (*PRIMARY,'rolling','learned'):
        if (NATIVE/'manifests'/(s+'.json')).exists():run_group(s)
    fixed8_repeat()
    for s in ('live','rolling','learned'):
        dest=NATIVE/'scores'/s/'calendar_audit.json'
        if not dest.exists():calendars(s)
    if not (NATIVE/'forks/disturbed/pulse_audit.json').exists():disturbances()
    core=[NATIVE/'scores'/s/'cases.json' for s in PRIMARY]
    dest=NATIVE/'scores/contrasts.json'
    if all(f.exists() for f in core) and not dest.exists():
        rows=[r for f in core for r in json.loads(f.read_text())]
        put(dest,{a+'__minus__'+b:paired_records(rows,a,b) for a,b in comparisons()})
    extras=NATIVE/'scores/secondary_contrasts.json'
    if not extras.exists() and dest.exists() and all((NATIVE/'scores'/s/'verified.json').exists() for s in ('rolling','learned')):
        rows=[r for s in ('live','budget','rolling','learned') for r in json.loads((NATIVE/'scores'/s/'cases.json').read_text())]
        pairs=[('rollingturn_refresh','rollinglatest_refresh'),('creditturn_refresh','creditstate_refresh')]
        for name in ('rollingturn','rollinglatest','creditturn','creditstate'):
            pairs.extend([(name+'_refresh','schedule_refresh'),(name+'_refresh','fixed10')])
        put(extras,{a+'__minus__'+b:paired_records(rows,a,b) for a,b in pairs})
    return all((NATIVE/'forks'/s/'sensor_replay.json').is_file() for s in ('fit','validation','test','disturbed')) and extras.exists()


if __name__=='__main__':
    while not watch():
        time.sleep(25)
