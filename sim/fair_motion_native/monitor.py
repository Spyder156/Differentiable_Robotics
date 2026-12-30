"""Verify newly delivered native tapes, then rebuild the local reader atomically."""
import argparse
from collections import Counter
import datetime
import json
from pathlib import Path
import time

from audit import index, write
from graphics import build
from brief import report
from films import build as film_gallery
from donor_support import report as donor_support
from boundary_phase import report as boundary_phase
from task_table import build as task_table
from pulse_twins import report as pulse_twins
from pulse_response import run as pulse_response
from goal_progress import run as goal_progress
from training_exposure import score as training_exposure
from backbone_contrast import run as backbone_contrast
from cross_costs import run as calibrated_contrasts
from statistics import evaluate
from stress_audit import run as audit_shifts
from shift_sensitivity import evaluate as shift_sensitivity


def run(root, reference, until):
    while True:
        now=time.time(); logs=index(root); counts=Counter()
        for name in logs:
            parts=Path(name).parts
            if 'trials' in parts and name.endswith('.npz'):
                counts['/'.join(parts[:parts.index('trials')])]+=1
        write(root/'progress.json',dict(time_utc=datetime.datetime.fromtimestamp(now,datetime.timezone.utc).isoformat(),
            physical_trajectories=sum(counts.values()),groups=dict(counts)))
        for name,total in sorted(counts.items()):
            folder=root/name; scores=folder/'scores.json'
            if scores.exists() and json.loads(scores.read_text())['completed']==total:continue
            evaluate(folder,root,logs,True)
            build(root,reference,name)
            print(name,total,flush=True)
        audit_shifts(root)
        shift_sensitivity(root)
        donor_support(root)
        boundary_phase(root)
        pulse_twins(root)
        pulse_response(root)
        goal_progress(root)
        training_exposure(root)
        backbone_contrast(root)
        calibrated_contrasts(root)
        report(root)
        task_table(root)
        film_gallery(root)
        if time.time()>=until:break
        time.sleep(min(90,until-time.time()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('reference',type=Path);p.add_argument('--until',type=int,required=True)
    a=p.parse_args();run(a.root,a.reference,a.until)
