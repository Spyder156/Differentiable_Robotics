"""Hash the exact native evidence stored on the HDD and expose a reproducible inventory."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

from lock import sha


def inventory(root):
    area=root/'analysis';checkout=area/'native-checksums.jsonl';cache={}
    if checkout.exists():
        with checkout.open() as source:
            for line in source:
                r=json.loads(line);cache[r['row']]=r
    result=[];conditions=Counter()
    for row in sorted((root/'native/test').glob('*/rows/*.json')):
        key=row.relative_to(root).as_posix();info=json.loads(row.read_text());trace=root/info['trace_path']
        if not trace.is_file():continue  # A live mirror may publish one member of a pair first.
        raw_stat=row.stat();trace_stat=trace.stat();old=cache.get(key,{})
        sig=[raw_stat.st_size,raw_stat.st_mtime_ns,trace_stat.st_size,trace_stat.st_mtime_ns]
        if old.get('size_mtime')==sig:entry=old
        else:
            entry=dict(row=key,row_sha256=sha(row),trace=info['trace_path'],trace_sha256=sha(trace),size_mtime=sig,
                       model=info['model'],weights_sha256=info['weights_sha256'],gpu_uuid=info['gpu_uuid'],
                       start_digest=info['start_digest'],suite=info['suite'],task=info['task'],init=info['init'])
        result.append(entry);conditions[info['model']]+=1
    tmp=checkout.with_suffix('.part');dig=hashlib.sha256()
    with tmp.open('wb') as dst:
        for r in result:
            line=(json.dumps(r,separators=(',',':'),sort_keys=True)+'\n').encode();dig.update(line);dst.write(line)
    tmp.replace(checkout)
    summary=area/'native-inventory.json';tmp=summary.with_suffix('.part')
    summary_obj=dict(native_row_trace_pairs=len(result),unique_deployments=len(conditions),rows_by_deployment=dict(sorted(conditions.items())),
        inventory_sha256=dig.hexdigest(),paths_relative_to='multichunk HDD archive',scope='Merged native test deployments, including overlapping reference cohorts. The scientific reports specify paired inference and unique physical starts.')
    tmp.write_text(json.dumps(summary_obj,indent=2)+'\n');tmp.replace(summary)
    print(len(result),'archived native trajectory pairs in',len(conditions),'deployments',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--watch',action='store_true');a=p.parse_args()
    while True:
        inventory(a.root)
        if not a.watch:break
        time.sleep(700)
