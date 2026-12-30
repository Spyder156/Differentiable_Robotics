"""Retry only recoverable transport failures and bound native RAM after a client disconnect."""
import json
import time
from datetime import datetime,timezone
from pathlib import Path
import subprocess


def native_loop(operation,args,where):
    where=Path(where);log=where/'native.log'
    requested=args.width;stalled=0
    def count():
        p=where/'transport.jsonl'
        return sum(1 for _ in p.open()) if p.exists() else 0
    while True:
        outages=log.read_bytes().count(b'ConnectionError: Simulator closed its connection') if log.exists() else 0
        args.width=min(requested,2 if outages>=3 else 3 if outages else requested)
        begin=count()
        try:
            more=operation(args)
        except (RuntimeError,subprocess.CalledProcessError,EOFError,BrokenPipeError,ConnectionResetError) as exc:
            end=count();stalled=stalled+1 if end==begin else 0
            where.mkdir(parents=True,exist_ok=True)
            with(where/'retries.jsonl').open('a')as stream:
                stream.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),width=args.width,before=begin,after=end,
                    reason=str(exc),stalled=stalled))+'\n')
            if stalled>=4:raise
            time.sleep(8)
            continue
        stalled=0
        if not more:return
