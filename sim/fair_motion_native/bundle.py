"""Seal a portable photographed native reader with its numerical records and producer receipts."""
import argparse
import hashlib
import json
from pathlib import Path
import os
import zipfile

from audit import digest,index,write


def verified(root,full=False):
    logs=index(root);rows={};unchecked=[];groups={}
    for path in sorted(root.rglob('scores.json')):
        if 'reader' in path.relative_to(root).parts:continue
        stats=json.loads(path.read_text());rel=path.parent.relative_to(root)
        if 'raw' not in stats:continue
        groups[str(rel)]=dict(n=stats['completed'],goals=sum(z['all']['goals']for z in stats['tags'].values()),
                            queries=stats['actual_queries'],controls=stats['physical_controls'],score_sha256=digest(path))
        for raw,h in stats['raw'].items():
            location=rel/raw;assert logs.get(str(location))==h
            if full:assert digest(root/location)==h
            rows[str(location)]=h
    for rel,h in logs.items():
        if '/trials/' in rel and rel.endswith('.npz') and rel not in rows:unchecked.append(rel)
    assert not unchecked,('physical traces received and awaiting independent scoring',unchecked[:5],len(unchecked))
    return dict(groups=groups,physical_trajectories=len(rows),independent_full_file_digest_check=bool(full),physical_controls=sum(r['controls']for r in groups.values()),
                paid_motor_queries=sum(r['queries']for r in groups.values()),raw_trajectory_sha256=rows)


def pack(root,destination,full):
    root=root.resolve();audit=verified(root,full);write(root/'native_verified.json',audit)
    entries={};files=[]
    for p in sorted((root/'reader').rglob('*')):
        if p.is_file() and not p.name.endswith(('.part','.audit-part')):files.append((p,str(p.relative_to(root))))
    for p in sorted(root.rglob('*.json')):
        q=p.relative_to(root)
        if 'reader' in q.parts or any(x in q.parts for x in ('paired_audit','audits','tapes','pulse_checks','donor_support','boundary_phase','opposite_prefixes')):continue
        if p.is_file():files.append((p,str(Path('evidence')/q)))
    for p in sorted(root.rglob('transfers_*.jsonl')):files.append((p,str(Path('evidence')/p.relative_to(root))))
    directory=Path(__file__).parent
    for p in sorted(directory.iterdir()):
        if p.is_file() and p.suffix in ('.py','.sh','.json','.md','.html'):files.append((p,str(Path('source')/p.name)))
    destination.parent.mkdir(parents=True,exist_ok=True);tmp=destination.with_suffix('.part')
    with zipfile.ZipFile(tmp,'w',allowZip64=True,compression=zipfile.ZIP_DEFLATED,compresslevel=2)as z:
        intro=b'<!doctype html><html lang="en"><meta charset="utf-8"><meta http-equiv="refresh" content="0;url=reader/report.html"><title>Motion-based action timing</title><a href="reader/report.html">Open the scientific report</a></html>'
        z.writestr('START.html',intro);entries['START.html']=hashlib.sha256(intro).hexdigest()
        for p,key in files:
            data=p.read_bytes();entries[key]=hashlib.sha256(data).hexdigest()
            c=zipfile.ZIP_STORED if p.suffix in ('.jpg','.png','.npz','.pdf') else zipfile.ZIP_DEFLATED
            z.writestr(key,data,compress_type=c,compresslevel=2 if c==zipfile.ZIP_DEFLATED else None)
        z.writestr('SHA256.json',json.dumps(entries,sort_keys=True,indent=2))
    with zipfile.ZipFile(tmp)as z:
        assert set(z.namelist())==set(entries)|{'SHA256.json'};assert z.testzip() is None
        for key,h in entries.items():
            with z.open(key)as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h
    os.replace(tmp,destination)
    receipt=dict(bundle=destination.name,sha256=digest(destination),files=len(entries)+1,photographed_physical_trajectories=audit['physical_trajectories'],
                 raw_receipt_sha256=digest(root/'native_verified.json'),sealed_size=destination.stat().st_size)
    write(destination.with_suffix('.json'),receipt);return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('output',type=Path);p.add_argument('--full',action='store_true')
    a=p.parse_args();print(json.dumps(pack(a.root,a.output,a.full)))
