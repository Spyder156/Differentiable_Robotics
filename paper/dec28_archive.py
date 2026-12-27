"""Cross-check the final visual report against archived study receipts and native counts."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile


def digest(p):
    s=sha256()
    with p.open('rb') as f:
        while b:=f.read(1<<20):s.update(b)
    return s.hexdigest()


def read(p):
    return json.loads(p.read_text())


def verify(h):
    checked={}
    def counts(folder,pattern,want):
        files=sorted((h/folder).glob(pattern))
        if len(files)!=want:raise ValueError((folder,pattern,want,len(files)))
        checked[folder+'/'+pattern]=len(files)
    for part,n in [('train',72),('val',18),('test',132),('verify',8)]:counts('dec28_timing_tree/'+part,'*.npz',n)
    for part,n in [('train',180),('test',72),('verify',8)]:counts('dec28_timing_values/'+part,'*.npz',n)
    a=read(h/'dec28_timing_values/summary.json');b=read(h/'dec28_timing_tree/summary.json')
    assert (a['fresh_test_roots'],a['online_exact'],a['total_source_roots'])==(72,24,252)
    assert (b['goal_requests'],b['online_exact'])==(132,16)
    counts('dec28_straight/closed_reach/scenes','*.npz',176)
    counts('dec28_straight/confirm_reach/scenes','*.npz',156)
    for part in ('scenes','cross/scenes'):
        counts('dec28_straight/paired_camera/'+part,'*.npz',156)
    full=read(h/'dec28_straight/paired_camera/cross/verification.json')
    assert full['learned_rollouts_across_both_panels']==936 and full['original_dino_exact']==156
    counts('dec28_servo/native','*.npz',72)
    for p,w in [('dec28_policy/corrective/verified.json',('episodes',320)),('dec28_clock/act_metric/verified.json',('native',400)),
                ('dec28_straight/closed_reach/verification.json',('visual_choices_reconstructed',1408))]:
        d=read(h/p);assert d[w[0]]==w[1],p
    report=read(h/'dec28_policy/audit/summary.json');assert report['counts']==report['planned']
    clocks=h/'dec28_workers/clock'
    assert read(clocks/'remote_evidence.json')==read(clocks/'local_evidence.json')
    workers={n:read(h/'dec28_workers'/n/'worker_retired.json') for n in ('clock','vision','recovery','policy')}
    if len({x['id'] for x in workers.values()})!=4 or any(x['id']=='irm18g4r43vnmm' for x in workers.values()):raise ValueError('Worker inventory')
    doc=h/'dec28-study.html';bundle=h/'dec28-study-offline.zip'
    required=['dec28-brief.pdf','dec28-brief.html','dec28_straight/confirm_reach/decisions.json','dec28_servo/switches/index.html',
              'dec28_straight/paired_camera/index.html','dec28_straight/paired_camera/cross/goals.csv',
              'dec28_timing_tree/viewer/index.html','dec28_timing_values/summary.json','dec28_clock/act_metric/index.html',
              'dec28_servo/index.html','dec28_straight/closed_reach/index.html','dec28_policy/corrective/index.html',
              'dec28_clock/broad_report.json','dec28_clock/metric_controls/summary.json','dec28_clock/continuous/gradient_native_summary.json']
    deployment='dec28_straight/paired_camera/source_versions.json'
    if (h/deployment).is_file():required.append(deployment)
    html=doc.read_text()
    if any(p not in html for p in required):raise ValueError('Incomplete reader references: '+str([p for p in required if p not in html]))
    with tempfile.TemporaryDirectory(prefix='final-reader-test-',dir=h) as work:
        path=Path(work)
        with ZipFile(bundle) as z:
            manifest=json.loads(z.read('evidence-manifest.json'))
            if any(p not in manifest for p in required):raise ValueError('Missing bundled exhibit')
            for name,expected in manifest.items():
                rel=Path(name)
                if rel.is_absolute() or '..' in rel.parts:raise ValueError(name)
                data=z.read(name)
                if sha256(data).hexdigest()!=expected:raise ValueError(name)
                target=path/rel;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
        result=subprocess.run([sys.executable,str(Path(__file__).with_name('dec28_browser_check.py')),str(path)],capture_output=True,text=True)
        if result.returncode:raise RuntimeError(result.stderr)
        browser=read(path/'dec28_clock/offline_browser_check.json')
    studies=['dec28_timing_values/summary.json','dec28_timing_tree/summary.json','dec28_timing_values/decision_audit.json',
             'dec28_timing_tree/decision_audit.json','dec28_clock/metric_controls/summary.json',
             'dec28_clock/metric_replication/summary.json','dec28_clock/act_metric/audit.json','dec28_clock/broad_report.json',
             'dec28_clock/fusion_live_report.json','dec28_straight/closed_reach/verification.json','dec28_policy/corrective/verified.json','dec28_servo/verified.json',
             'dec28_straight/confirm_reach/verification.json','dec28_servo/switches/verified.json','dec28_straight/paired_camera/cross/verification.json',
             'dec28_straight/paired_camera/command_contrast.json',
             'dec28_segmental/results/study_summary.json','dec28_straight/offgrid/results.json','dec28_straight/turn_transfer/offgrid_summary.json']
    if (h/deployment).is_file():studies.append(deployment)
    info=dict(receipts={name:digest(h/name) for name in studies},native_counts=checked,retired_workers=workers,
              verified_clock_archive=read(clocks/'local_evidence.json'),portable_exhibits=len(manifest),portable_bytes=bundle.stat().st_size,
              bundle_sha256=digest(bundle),offline_browser=browser,reader_sha256=digest(doc))
    dest=h/'dec28-study-verification.json';tmp=dest.with_suffix('.part');tmp.write_text(json.dumps(info,indent=1));tmp.replace(dest)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('hdd',type=Path);verify(p.parse_args().hdd)
