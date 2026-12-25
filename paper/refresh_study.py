"""Mirror the physical timing studies and rebuild the internal working paper through the study window."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/'sim/full_transfer'))
from stage_heads import stage as stage_transfer_heads
from aggregate import aggregate as combine_transfers

STUDY_END = datetime.fromisoformat('2026-12-25T17:37:00+00:00')
ORIGINAL = ('213.173.110.156', '28201')
FOUNDATION = ('149.36.0.171','23063')
OUTCOMES = ('176.124.69.197', '16928')
FORECAST = ('149.36.1.7', '24387')
CONTACT = ('176.124.69.197', '10318')


def mirror(device, source, destination, extra_excludes=()):
    host, port = device
    destination.mkdir(parents=True,exist_ok=True)
    run = subprocess.run(['rsync','-rtq','--safe-links','--delay-updates','--timeout=45',
        '--exclude=*.partial','--exclude=*.part','--exclude=__pycache__',*extra_excludes,'-e',
        f'ssh -o BatchMode=yes -o ConnectTimeout=10 -i ~/.runpod/ssh/runpodctl-ssh-key -p {port}',
        f'root@{host}:{source}/', str(destination)+'/'],timeout=150)
    if run.returncode not in (0,24):
        raise RuntimeError(f'Mirror from {source} exited {run.returncode}')


def command(script,*args):
    subprocess.run([sys.executable,str(REPO/script),*map(str,args)],check=True,timeout=240)


def refresh(archive):
    study=archive/'full_chunks_dec25'
    jobs = [(OUTCOMES,'/workspace/aktok/multichunk/repeated_outcomes_strict',study/'repeated_outcomes_strict','sim/token_forks/score_repeated.py'),
            (ORIGINAL,'/workspace/aktok/motor_transfer',study/'motor_transfer','encoder/motor_transfer/score.py'),
            (FORECAST,'/workspace/aktok/multichunk/forecast_strict',study/'forecast_strict','encoder/forecast_token/summarize.py'),
            (FOUNDATION,'/workspace/aktok/multichunk/foundation_clock',study/'foundation_clock','encoder/foundation_clock/score.py'),
            (FOUNDATION,'/workspace/aktok/multichunk/foundation_outcomes',study/'foundation_outcomes','encoder/foundation_clock/score.py'),
            (FOUNDATION,'/workspace/aktok/multichunk/unseen_instructions',study/'unseen_instructions','encoder/foundation_clock/score.py'),
            (FOUNDATION,'/workspace/aktok/multichunk/predictive_token',study/'predictive_token','encoder/foundation_clock/score.py'),
            (OUTCOMES,'/workspace/aktok/multichunk/full_transfer',study/'full_transfer','encoder/foundation_clock/score.py')]
    if (study/'contact_worker/pod.json').is_file() and not (study/'contact_worker/terminated.json').is_file():
        jobs.append((CONTACT,'/workspace/aktok/multichunk/contact_forks',study/'contact_forks','encoder/foundation_clock/score.py'))
    retired={device for device,folder in [(FOUNDATION,'secondary'),(OUTCOMES,'worker'),(FORECAST,'vision'),(CONTACT,'contact_worker')]
             if (study/folder/'terminated.json').is_file()}
    for device,source,dest,script in jobs:
        try:
            if device not in retired:mirror(device,source,dest)
            if script.endswith("foundation_clock/score.py") and not (dest/"protocol.json").is_file():continue
            command(script,dest)
        except (RuntimeError,subprocess.SubprocessError) as e:
            print(datetime.now(timezone.utc).isoformat(),str(e),flush=True)
    for name in ('plan_native_long','plan_native_new'):
        try:
            if OUTCOMES not in retired:mirror(OUTCOMES,'/workspace/aktok/multichunk/'+name,study/name)
        except (RuntimeError,subprocess.SubprocessError) as e:
            print(datetime.now(timezone.utc).isoformat(),str(e),flush=True)
    command('encoder/plan_horizon/compare.py',study)
    scaling=study/'foundation_scale'
    if (scaling/'protocol.json').is_file():
        try:
            if FORECAST not in retired:mirror(FORECAST,'/workspace/aktok/multichunk/foundation_scale',scaling,('--exclude=windows/',))
            for panel in ('small_long','large_long','small_new','large_new'):
                if (scaling/panel/'native').is_dir():command('encoder/foundation_clock/score.py',scaling/panel)
            command('encoder/foundation_scale/compare.py',scaling)
            if not (scaling/'shared_plan_parity.json').exists():command('encoder/foundation_scale/verify_shared.py',study)
        except (RuntimeError,subprocess.SubprocessError) as e:
            print(datetime.now(timezone.utc).isoformat(),str(e),flush=True)
    stage_transfer_heads(study)
    combine_transfers(study)
    for data,heads in [('foundation_clock','foundation_clock'),('foundation_clock','predictive_token'),('foundation_scale','foundation_scale')]:
        head=study/heads/'heads/test.json';out=study/heads/'placement.json'
        if head.is_file() and (not out.exists() or out.stat().st_mtime<head.stat().st_mtime):
            command('encoder/foundation_clock/placement.py',study/data,head,out)
    contact_audit=study/'contact_forks/prefix_audit.json'
    if not contact_audit.exists() and (study/'contact_forks/heads/paired.json').exists():
        command('sim/contact_forks/prefix_audit.py',study)
    command('paper/render.py',archive)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('archive',type=Path)
    cli.add_argument('--watch',action='store_true')
    args=cli.parse_args()
    while datetime.now(timezone.utc)<STUDY_END:
        try:
            refresh(args.archive)
        except Exception as exc:
            print(datetime.now(timezone.utc).isoformat(),repr(exc),flush=True)
            if not args.watch:raise
        if not args.watch:break
        time.sleep(min(180,max(0,(STUDY_END-datetime.now(timezone.utc)).total_seconds())))
