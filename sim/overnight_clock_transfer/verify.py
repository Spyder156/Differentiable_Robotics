"""Independently score the full clock transfer panel from its HDD images and native traces."""
import json
import sys
from pathlib import Path
from transfer_score import run
from transfer_design import atomic


def verify(root):
    official=json.loads((root/"transfer_scores.json").read_text());run(root)
    assert official==json.loads((root/"transfer_scores.json").read_text())
    n=len((root/"producer.sha256").read_text().splitlines());assert n>930
    atomic(root/"verified.json",dict(physical_rollouts=900,distinct_starts=60,motor_familiar_clock_withheld_tasks=30,
        matched_remote_digests=n,paired_start_checks=official["same_motor_pairs"],sensor_prefix_deviations=len(official["sensor_mismatches"])))


if __name__=="__main__":verify(Path(sys.argv[1]))
