"""Create a standalone native-evidence reader for the original signed-turn retrieval test."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from turn_reader_audit import run,load,write

def build(base,refresh):
    dest=base/'turn_transfer';r=dest/'reader'
    if refresh or not (r/'audit.json').exists():r,audit,cases=run(base)
    else:audit,cases=load(r/'audit.json'),load(r/'cases.json')
    here=Path(__file__).parent
    shutil.copyfile(here/'turn_reader.html',r/'index.html');shutil.copyfile(here/'turn_reader.js',r/'interface.js')
    shutil.copyfile(dest/'protocol.json',r/'protocol.json');shutil.copyfile(dest/'scores.json',r/'archive_scores.json')
    (r/'display_data.js').write_text('window.turnEvidence='+json.dumps(dict(audit=audit,cases=cases),separators=(',',':'),allow_nan=False)+';\n')
    packet=dest/'turn-transfer-reader.zip';tmp=packet.with_suffix('.part')
    with ZipFile(tmp,'w',compression=ZIP_DEFLATED,compresslevel=5) as archive:
        for p in sorted(r.rglob('*')):
            if p.is_file() and 'qa' not in p.relative_to(r).parts and p.suffix!='.part':archive.write(p,str(p.relative_to(r)))
    with ZipFile(tmp) as archive:assert archive.testzip() is None
    tmp.replace(packet)
    with packet.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    info=dict(eligible_cases=len(cases),independent_predictions=audit['recomputed_feature_margins'],paired_filmstrips=len(list((r/'frames').glob('*.webp'))),bytes=packet.stat().st_size,sha256=digest,entry='reader/index.html',zip=packet.name)
    write(dest/'reader_receipt.json',info);print(json.dumps(info),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('--refresh',action='store_true');a=p.parse_args();build(a.base,a.refresh)
