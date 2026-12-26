"""Verify and package the portable evidence for the matched native motors."""
import hashlib
import base64
import json
from pathlib import Path
import sys
from zipfile import ZipFile,ZIP_DEFLATED

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def run(root):
    model_ledger={}
    for receipt in sorted((root/'models').glob('*.json')):
        r=json.loads(receipt.read_text());ck=receipt.with_suffix('.pt')
        if sha(ck)!=r['model']:raise ValueError(ck)
        model_ledger[ck.name]=r['model']
    files=sorted((root/'rows').glob('*.npz'))
    if len(files)!=208 or len(model_ledger)!=6:raise ValueError('Await all original and supplementary trials')
    ledger=dict(traces={p.name:sha(p) for p in files},models=model_ledger)
    (root/'checksums.json').write_text(json.dumps(ledger,indent=2))
    page=root/'index.html';doc=page.read_text()
    if 'id="motor-paper-figure"' not in doc:
        image=base64.b64encode((root/'act-destination.png').read_bytes()).decode()
        figure='<figure id="motor-paper-figure"><img alt="Matched held-out command errors and real ACT and hybrid native camera frames" src="data:image/png;base64,'+image+'"></figure>'
        page.write_text(doc.replace('<h2>Matched native camera footage</h2>',figure+'<h2>Matched native camera footage</h2>'))
    zipname=root/'act-destination-evidence.zip'
    with ZipFile(zipname,'w',ZIP_DEFLATED,compresslevel=6) as z:
        for n in ('index.html','act-destination.pdf','act-destination.png','extra-complete.json','offline_ages.json','checksums.json','code/PROTOCOL.md'):z.write(root/n,n)
    with ZipFile(zipname) as z:
        if z.testzip():raise ValueError('Corrupt portable archive')
    receipt=dict(native_traces=208,training_checkpoints=6,sha256=sha(zipname),bytes=zipname.stat().st_size)
    (root/'verified.json').write_text(json.dumps(receipt,indent=2));print(receipt)

if __name__=='__main__':run(Path(sys.argv[1]))
