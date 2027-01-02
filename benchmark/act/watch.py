"""Refresh source/outcome receipts while accepting only verified local native records."""
import json,time,traceback,subprocess
from pathlib import Path
from score import DEFAULT,grade,save
from wide_score import verify as verify_wide
from followup_score import verify as verify_followup
from reader import movie,render
from terminal_diagnostics import analyze
from intermediate_score import verify as verify_intermediate
from warm_score import verify as verify_warm
from trace_score import verify as verify_traces
r=DEFAULT;previous=None
while not (r/'worker/retired.json').exists():
    try:
        if (r/'profiles/budgets.json').exists():
            count=sum(1 for p in r.glob('runs/*/*/*/*.npz'))
            if count!=previous:
                d=grade(r);previous=count;analyze(r);render(r);print('source',d['source_verified'],'held',d['primary_verified'],flush=True)
            if (r/'profiles/native_complete.json').exists() and count==1400:
                if not (r/'profiles/geometry_trace/verified.json').exists():
                    verify_traces(r)
                if not (r/'core_audited.json').exists():
                    d=grade(r);save(r/'core_audited.json',dict(source=d['source_verified'],held=d['primary_verified'],native_files=count,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
                if (r/'wide/native_complete.json').exists() and not (r/'wide/verified.json').exists():
                    verify_wide(r)
                if (r/'followup/complete.json').exists() and not (r/'followup/verified.json').exists():
                    verify_followup(r)
                if (r/'intermediate_timing/native_complete.json').exists() and not (r/'intermediate_timing/verified.json').exists():
                    verify_intermediate(r)
                if (r/'warm/native_complete.json').exists() and not (r/'warm/verified.json').exists():
                    verify_warm(r)
                if (r/'warm/verified.json').exists() and (r/'intermediate_timing/verified.json').exists() and (r/'profiles/inference_cost.json').exists() and (r/'followup/verified.json').exists() and (r/'wide/verified.json').exists():
                    movie(r);analyze(r);render(r);grade(r,full=True);render(r);break
    except Exception as e:
        print(type(e).__name__,str(e),flush=True)
    time.sleep(50)
