"""Drain the previous simulator before finishing its weighting roster on released existing slots."""
import json
import re
import time
from pathlib import Path

from native_route import N,read,save


def main():
    confirm=list((N/'digests').glob('confirm_*/*.json'))
    assert len(confirm)==192
    weights=read(N/'weight_panels.json')['variants']
    tags={v['tag'] for v in weights}
    original=read(N/'secondary.json')['variants']
    start=N/'weight_assignment.json'
    if not start.is_file():
        assert tags<={v['tag'] for v in original}
        counts={tag:len(list((N/'digests'/tag).glob('*.json'))) for tag in tags}
        save(start,dict(utc=time.time(),previously_written=counts,all_tags=sorted(tags),total=480,
            procedure='The same enrolled 480 teacher-pinned cases. Two newly free physical clients take only as-yet unrecorded cases. Original B8 perception, frozen checkpoint and teacher fallback arithmetic unchanged. New runner waits for two reports of zero active weighted episodes from the original worker.'))
    save(N/'secondary.json',dict(variants=[v for v in original if v['tag'] not in tags]))
    marker=N/'weight_drained.json'
    if marker.exists():return
    log=N/'logs/runner.log'
    with log.open() as f:
        f.seek(0,2);clear=0;records=[]
        while clear<2:
            line=f.readline()
            if not line:
                time.sleep(2);continue
            current=re.search(r"busy [0-9]+ tags (\[.*\])",line)
            if current is None:continue
            clear=clear+1 if not any(tag in current.group(1) for tag in tags) else 0
            records.append(line.strip())
    save(marker,dict(utc=time.time(),last_two_primary_reports=records[-2:],observed_weighted_active=0,
         completed_before_takeover={tag:len(list((N/'digests'/tag).glob('*.json'))) for tag in tags}))


if __name__=='__main__':main()
