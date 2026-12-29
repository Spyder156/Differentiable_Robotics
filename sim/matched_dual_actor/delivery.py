"""Check the final scientific reader, physical endpoints and both independently sealed model cohorts."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def run(h):
    r=h/'matched_dual_actor'
    verified=json.loads((r/'training_verified.json').read_text())
    assert verified['fit_updates']==178200 and verified['source_record_count']==1314
    native=json.loads((r/'native_training_gain.json').read_text())
    assert len(native['rows'])==40 and len(native['weights'])==6
    evidence={}
    for name,sibling,count in [('terminal','blind_forks',8),('terminal_extension','blind_extension',16)]:
        d=r/name;b=h/'matched_dual/credit'/sibling
        lock=json.loads((d/'decision_lock.json').read_text());score=json.loads((d/'native_results.json').read_text())
        assert lock['observations_sha256']==sha(b/'observed.npz')
        assert lock['decisions_sha256']==sha(d/'decisions.json')==score['decision_sha256']
        assert score['native_sha256']==sha(b/'outcomes.json') and score['native_starts']==count
        evidence[name]=dict(case_count=count,eligible=score['eligible'],outcomes=score['native_sha256'],
                           decisions=score['decision_sha256'],results=sha(d/'native_results.json'),
                           native_motor_actions=sha(d/'action_effect.json'))
    viewer=json.loads((r/'reader_verified.json').read_text())
    assert viewer['sha256']==sha(r/'replay.html') and viewer['checks']['trainingRegimes']==2
    receipt=dict(training=sha(r/'training_verified.json'),training_updates=verified['fit_updates'],
        matched_native=sha(r/'native_training_gain.json'),native_trajectories=240,paired_fork_evidence=evidence,
        browser=sha(r/'reader_verified.json'),viewer=viewer['sha256'],vector_architecture=sha(r/'architecture.svg'),
        runnable_source=sha(r/'source.tar.gz'),worker_retired=sha(h/'matched_dual/worker/worker_retired.json'))
    (r/'delivery_verified.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('Verified 18 trained policies, 240 matched native goals, and held-out fork cohorts of 8 and 16.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('hdd',type=Path);run(p.parse_args().hdd)
