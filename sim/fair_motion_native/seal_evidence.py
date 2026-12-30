"""Rebuild, verify, and package the completed native experiments from immutable raw tapes."""
import argparse
from pathlib import Path
import subprocess
import sys


def main(a):
    code=Path(__file__).resolve().parent
    runs=[('statistics.py',['--full']),('stress_audit.py',['--full']),('shift_sensitivity.py',[]),
          ('cross_costs.py',['--full']),('donor_support.py',[]),('boundary_phase.py',[]),('pulse_twins.py',[]),('pulse_response.py',['--full']),('goal_progress.py',[]),('backbone_contrast.py',[]),
          ('training_exposure.py',[]),('clock_evidence.py',[]),('gate_parts.py',[]),('graphics.py',['--reference',str(a.prior_native)]),('pulse_camera_figure.py',[]),
          ('films.py',[]),('task_table.py',[]),('brief.py',[]),('check_reader.py',[]),
          ('bundle.py',[str(a.archive),'--full'])]
    for script,extra in runs:
        subprocess.run([sys.executable,str(code/script),str(a.native),*extra],check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('native',type=Path)
    p.add_argument('--prior-native',type=Path,required=True)
    p.add_argument('--archive',type=Path,required=True)
    main(p.parse_args())
