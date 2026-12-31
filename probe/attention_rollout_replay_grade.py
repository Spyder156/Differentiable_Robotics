"""Verify preselected real camera replays of all six repeated compute selectors."""
import json
import time
from attention_rollout_protocol import NATIVE,digest
from attention_rollout_publication import put,open_allowed
from attention_rollout_mirror import copy


def run():
    out=NATIVE/'scores/live/replayed_utilities.json'
    if out.exists():return True
    if not open_allowed('test'):return False
    manifest=NATIVE/'live_replay_manifest.json';spec=json.loads(manifest.read_text())
    dest=NATIVE/'replay_checks';copy('replay_checks',dest)
    files=[dest/(key+'.json') for key in spec['ids']]
    if not all(p.exists() for p in files):return False
    rows=[json.loads(p.read_text()) for p in files];assert len(rows)==48
    checks=[v for r in rows for v in r['checks']]
    exact=[v for r in rows for v in r['checks'] if r['first_sensor_drift'] is None or r['first_sensor_drift']>v['t']]
    raw=[v['score_error'] for v in exact if v['score_error'] is not None]
    result=dict(trajectories=48,checks=len(checks),real_decisions_reproduced=sum(c['decision_equal'] for c in checks),
                exact_history_checks=len(exact),exact_history_choices_reproduced=sum(c['decision_equal'] for c in exact),
                median_abs_score_error=sorted(raw)[len(raw)//2] if raw else None,
                max_abs_score_error=max(raw) if raw else None,
                exact_full_sensor_histories=sum(r['first_sensor_drift'] is None for r in rows),
                exact_reset=sum(r['initial_exact'] for r in rows),equal_goal=sum(r['official_stop_equal'] for r in rows),
                exact_final_fingerprint=sum(r['final_fingerprint_exact'] for r in rows),
                expected_roster=digest(manifest.read_bytes()),files={p.name:digest(p.read_bytes()) for p in files})
    put(out,result);return True


if __name__=='__main__':
    while not run():time.sleep(25)
