"""Run prespecified enrichment in complete, bounded waves on the three original slots."""
from datetime import datetime,timedelta,timezone
import time
import subprocess
import sys
import enrich
from enrich import ROOT,OUT,ARMS,record,digest,HERE

if __name__=='__main__':
    cutoff=datetime(2026,12,31,13,32,tzinfo=timezone.utc)
    while not (ROOT/'complete.json').exists() and datetime.now(timezone.utc)<cutoff:time.sleep(25)
    assert (ROOT/'complete.json').exists(),'Primary was still active at the secondary cutoff'
    cases=enrich.enroll();start=time.monotonic();done=0
    for i in range(0,len(cases),10):
        block=cases[i:i+10]
        if all((OUT/'branches'/(c['id']+'_'+a+'.npz')).is_file()for c in block for a in ARMS):
            done+=len(block);continue
        # A complete ten-event, five-arm wave is admitted with a conservative measured duration reserve.
        reserve=max(11*60,1.6*(time.monotonic()-start)*len(block)/max(done,1)) if done else 12*60
        if datetime.now(timezone.utc)+timedelta(seconds=reserve)>cutoff:break
        # Candidate identity, target, all event choices, and ranking were already sealed for all cases.
        enrich.enroll=lambda: block
        for attempt in range(4):
            try:enrich.collect(3,27940);break
            except (OSError,ValueError,RuntimeError,AssertionError):
                if attempt==3:raise
                time.sleep(10)
        done+=len(block)
        record(OUT/'wave_state.json',dict(completed=done,registered=len(cases),last=block[-1]['id'],finished=datetime.now(timezone.utc).isoformat()))
    args=[sys.executable,'-u',str(HERE/'enrich_verify.py')]
    if done<len(cases):args.append('--partial')
    subprocess.run(args,check=True)
    report=OUT/('progress.json'if done<len(cases)else'summary.json')
    record(OUT/'complete.json',dict(summary=digest(report),rows=done,registered=len(cases),complete=done==len(cases),cases=digest(OUT/'verified_cases.json'),closure=datetime.now(timezone.utc).isoformat()),True)
