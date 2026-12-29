"""Verify the complete authorized cohort before releasing the receipted RunPod instance."""
import argparse,hashlib,json,os,time
from pathlib import Path


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()

def put(path,value):
    tmp=path.with_suffix('.part');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)

def seal(root):
    # The registered direct-fixed follow-up completes after the original three-way report.
    while not (root/'direct_fixed/published.json').is_file():time.sleep(10)
    from integrate_direct import integrate
    integrate(root)
    for f in ('fit.complete','native_0.complete','native_1.complete','clock_only/native.complete','common_hazards/published.json','fresh_replication/published.json','audit.complete','rank.complete','cadence.complete','precision.complete','geometry_reader.complete','films.complete','native_summary.json','clock_only/summary.json','published.json','reader/index.html','reader/geometry.js','reader/replays.js','reader/results.js','fork_verified.sha256','protocol.json','report.md','reader_package.json','physical-time-reader.zip'):
        assert (root/f).is_file(),f
    counts={}
    for d,pat,n in [('native','*/*.npz',3600),('clock_only/native','*/*.npz',480),('common_hazards/native','*/*.npz',480),('fresh_replication/native','*/*.npz',360),('reader/fresh_replays','*.webp',120),('direct_fixed/native','*/*/*.npz',360),('reader/direct_replays','*.webp',40),('models','*.pt',18),('ranks','*.json',18),('cadence','*.json',18),('precision','*.json',18),('conditioning','*.json',18),
                    ('reader/geometry','*.webp',80),('reader/replays','*.webp',640),('legacy_tapes/native/fixed_11_fixed','*.npz',80),('reference/models','*.pt',12)]:
        count=len(list((root/d).glob(pat)));assert count==n,(d,count,n);counts[d]=count
    spec=json.loads((root/'protocol.json').read_text())
    for k,v in spec['trainer_sha256'].items():assert sha(root/'code'/k)==v
    for seed in spec['seeds']:
        fingerprints=[]
        for v in spec['modes']:
            p=root/'models'/f'{v}_{seed}.pt';receipt=json.loads((root/'locks'/f'{v}_{seed}.json').read_text())
            assert sha(p)==receipt['weight'] and receipt['protocol']==sha(root/'protocol.json')
            assert len(receipt['history'])==4 and receipt['examples']==120000
            fingerprints.append(receipt['batch_schedule'])
            assert (root/'audits'/f'{v}_{seed}.json').is_file()
        assert len(set(fingerprints))==1
    assert len(list((root/'audits').glob('original*.json')))==18
    exclusions={'data','legacy','logs','__pycache__','.incomplete','remote_complete.json','remote_hashes.jsonl','local_verification.json','budget_guard.txt'}
    keys=[]
    for parent,dirs,files in os.walk(root,followlinks=False):
        d=Path(parent);dirs[:]=sorted(x for x in dirs if x not in exclusions and not (d/x).is_symlink())
        for nm in sorted(files):
            p=d/nm
            if nm in exclusions or p.suffix in {'.part','.pyc','.tmp'} or p.is_symlink() or not p.is_file():continue
            keys.append((str(p.relative_to(root)),p.stat().st_size,sha(p)))
    manifest=root/'remote_hashes.jsonl';part=manifest.with_suffix('.part')
    part.write_text(''.join(json.dumps({'path':k,'size':n,'sha256':s},separators=(',',':'))+'\n' for k,n,s in sorted(keys)));part.replace(manifest)
    put(root/'remote_complete.json',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),counts=counts,files=len(keys),bytes=sum(n for _,n,_ in keys),sha256_manifest=sha(manifest)))

def verify(root):
    doc=json.loads((root/'remote_complete.json').read_text());p=root/'remote_hashes.jsonl';assert sha(p)==doc['sha256_manifest']
    keys=[json.loads(s) for s in p.read_text().splitlines()];assert len(keys)==doc['files'] and sum(k['size'] for k in keys)==doc['bytes']
    for row in keys:
        target=root/row['path']
        if not target.is_file() or target.stat().st_size!=row['size'] or sha(target)!=row['sha256']:raise ValueError(row['path'])
    put(root/'local_verification.json',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),verified_files=len(keys),verified_bytes=doc['bytes'],sha256_manifest=doc['sha256_manifest']))
if __name__=='__main__':
    s=argparse.ArgumentParser();s.add_argument('op',choices=['seal','verify']);s.add_argument('root',type=Path);a=s.parse_args();(seal if a.op=='seal' else verify)(a.root)
