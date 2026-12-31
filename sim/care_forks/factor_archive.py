"""Create a single portable study after the independently registered phase factorial finishes."""
from tempfile import TemporaryDirectory
from pathlib import Path
import json
import shutil
import sys
import time
import zipfile
import hashlib
from study import ROOT,HERE,record,digest
from enrich import OUT
from factor_reader import build
sys.path.insert(0,str(HERE.parents[1]/'artifacts/overnight_physics'))
from check_bundle import browser,PIXELS
sys.path.pop(0)

def archive():
    build();reader=ROOT/'reader';sub=reader/'jaw-factorial'
    for src in ('protocol.json','enrollment_lock.json','verified_cases.json','complete.json','all_starts.json','transport.jsonl'):shutil.copyfile(OUT/src,sub/src)
    if (OUT/'preflight_correction.json').is_file():shutil.copyfile(OUT/'preflight_correction.json',sub/'preflight_correction.json')
    p=reader/'results.html';s=p.read_text();link='<a href="jaw-factorial/index.html">Arm-versus-jaw counterfactuals</a>'
    if link not in s:p.write_text(s.replace('</nav>',' · '+link+'</nav>',1))
    prior=ROOT/'care-fork-reader.zip';assert digest(prior)==json.loads((ROOT/'archive_verified.json').read_text())['zip']
    dst=ROOT/'care-study-complete.zip';tmp=dst.with_suffix('.partial');checks={}
    with zipfile.ZipFile(prior)as old,zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1)as z:
        for name in old.namelist():
            b=p.read_bytes()if name=='results.html'else old.read(name);z.writestr(name,b);checks[name]=hashlib.sha256(b).hexdigest()
        for f in sorted(sub.rglob('*')):
            if f.is_file():
                key=str(f.relative_to(reader));z.write(f,key);checks[key]=digest(f)
    with zipfile.ZipFile(tmp)as z:
        names=z.namelist();assert len(names)==len(set(names))==len(checks) and z.testzip()is None
        for n in names:assert hashlib.sha256(z.read(n)).hexdigest()==checks[n]
    tmp.replace(dst);qa=ROOT/'portable_qa';qa.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=qa)as t:
        d=Path(t);unpacked=d/'study'
        with zipfile.ZipFile(dst)as z:z.extractall(unpacked)
        with browser(d/'chrome')as c:
            c.go((unpacked/'results.html').as_uri());assert c.evaluate('document.querySelector(\'a[href="jaw-factorial/index.html"]\')!==null')
            c.go((unpacked/'jaw-factorial/index.html').as_uri())
            manifest=c.evaluate('''(async()=>{let out=[];for(const i of new Set([0,Math.floor(cases.length/2),cases.length-1])){E('id').selectedIndex=i;select();await Promise.all(imgs.map(p=>p.decode()));E('time').value=E('time').max;draw();if(!imgs.every(p=>p.naturalWidth>0)||document.querySelectorAll('.photos canvas').length!==10)throw Error('Missing films');E('fj').click();if(+E('time').value!==active.event)throw Error('Fork seek');out.push(active.id)}return {cases:cases.length,tested:out}})()''')
            assert not c.errors and not c.http_failures;c.screenshot(qa/'jaw-factorial.png')
    record(ROOT/'complete_archive_verified.json',dict(bytes=dst.stat().st_size,sha=digest(dst),members=len(checks),main=digest(ROOT/'archive_verified.json'),factor=digest(OUT/'complete.json'),browser=manifest),True)
if __name__=='__main__':
    while not ((ROOT/'archive_verified.json').is_file()and(OUT/'complete.json').is_file()):time.sleep(25)
    archive()
