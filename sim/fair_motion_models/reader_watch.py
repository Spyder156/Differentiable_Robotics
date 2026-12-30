"""Keep the local publication reader synchronized with independently verified study outputs."""
import time
from pathlib import Path

from mirror import BASE
from reader_report import build


def receipts():
    patterns=('native/*/final/2400/balanced_core/*_11_live.json','compute/*.json','contact/paired_intervals.json','demonstrations/scale/paired_summary.json','models/family_*.json','curvature/models/family_*.json','intact/models/family_*.json','bridge/models/family_*.json','demonstrations/*_complete.json','demonstrations/quota_cross/summary.json','curvature_credit/report.json','curvature_credit_240/report.json','contact/encoders/*/complete.json','reader/bend/verified.json')
    return sorted((str(p),p.stat().st_mtime_ns)for pattern in patterns for p in BASE.glob(pattern))


def main():
    previous=None
    required=('demonstrations/scale/complete.json','intact/archive_verified.json','bridge/archive_verified.json','curvature/archive_verified.json','curvature_credit/report.json','curvature_credit_240/report.json','contact/complete.json','demonstrations/quota_cross/summary.json','reader/bend/verified.json','demonstrations/curvature_complete.json')
    while True:
        current=receipts()
        if current!=previous:build();previous=current
        if all((BASE/key).is_file() for key in required):return
        time.sleep(30)


if __name__=='__main__':main()
