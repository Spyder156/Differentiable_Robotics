"""Estimate outstanding native time from measured output rates of each separately owned lane."""
import json
import time
from pathlib import Path
from native_mirror import H,save


def load(p):
    return json.loads(p.read_text())


def main():
    n=H/'native'
    out=n/'lane_status.json'
    previous=load(out) if out.exists() else {}
    samples=previous.get('samples',[]) if 'weight' in previous.get('lanes',{}) else []
    route={'main':2160,'weight':480,'direct':320,'warm':80,'no_prior':96,'terminal_adaptation':480,'confirmation':192}
    while not (H/'native.archived.json').exists():
        p=load(n/'progress.json');counts=dict.fromkeys(route,0);now=time.time()
        for tag,completed in p['by_variant'].items():
            role='main'
            if tag.startswith('prior_'):role='no_prior'
            elif tag.startswith('direct_'):role='direct'
            elif tag.startswith('confirm_'):role='confirmation'
            elif tag.startswith('warm_'):role='warm'
            elif tag.startswith(('return_pg_','return_bc_')):role='terminal_adaptation'
            elif tag.startswith('weight_'):role='weight'
            counts[role]+=completed
        if not samples or now-samples[-1][0]>=55:samples.append([now,counts])
        lanes={}
        for name,count in counts.items():
            recent=[(t,v[name]) for t,v in samples if v.get(name,0)>0 and now-t<=25*60]
            rate=None
            if len(recent)>=5 and now-recent[0][0]>=240:
                rate=(count-recent[0][1])*60/(now-recent[0][0])
            rem=route[name]-count
            eta=None if rem and not rate else now+60*rem/rate if rem else now
            lanes[name]=dict(enrolled=route[name],verified=count,left=rem,paths_per_minute=rate,
                estimated_utc=time.strftime('%H:%M:%S',time.gmtime(eta)) if eta else None)
        save(out,dict(utc=p['utc'],enrolled=sum(route.values()),verified=p['verified'],lanes=lanes,samples=samples,
            note='Per-lane 25-minute measured throughput after initial records. The terminal cohort waits for both original source-fit receipts and its two assigned simulators. First five samples and idle source waits prevent a stable ETA.'))
        time.sleep(55)


if __name__=='__main__':
    main()
