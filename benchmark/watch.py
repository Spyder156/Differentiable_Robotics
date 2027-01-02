"""Refresh the local paper reader when verified rollout receipts change."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import time
import traceback

from benchmark.reader import build


def watch(root, until, interval):
    seen = None
    while True:
        files = [p for p in (root/"pi/held.csv",root/"act/held.csv") if p.is_file()]
        optional=(root/"act/results.json",root/"pi/source_returns.csv",root/"pi/extension/source_bank_end.json",
                  root/"act/volume/verified.json",root/"act/neutral_clock/verified.json",
                  root/"act/wide/verified.json",root/"act/followup/verified.json",
                  root/"act/warm/verified.json",root/"act/intermediate_timing/verified.json",
                  root/"act/profiles/issued_refresh_40000.json",root/"act/action_credit/verified.json",
                  root/"act_checks/gradient.json",root/"pi/benchmark/geometry_projection/verified.json",
                  root/"act/profiles/source_axes_40000.json")
        current = [(p, p.stat().st_mtime_ns, p.stat().st_size) for p in [*files,*optional] if p.is_file()]
        if current != seen:
            try:
                build(root,root/"report",files)
                seen = current
            except (ValueError, KeyError, OSError):
                # The previous page remains readable if a family export is mid-write or invalid.
                traceback.print_exc()
        seconds = (until-datetime.now(timezone.utc)).total_seconds()
        if seconds <= 0:
            break
        time.sleep(min(interval,seconds))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--until",type=datetime.fromisoformat,required=True)
    p.add_argument("--interval",type=int,default=120)
    args=p.parse_args()
    if args.until.tzinfo is None or args.interval<=0:
        p.error("Use a timezone-aware end time and positive interval")
    watch(args.root,args.until,args.interval)
