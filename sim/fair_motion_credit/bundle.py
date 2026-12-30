"""Build and inspect the disconnected native credit report, including actual camera pixel checks."""
import argparse
from functools import partial
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import shutil
import sys
import tempfile
from threading import Thread
import time
from zipfile import ZipFile,ZIP_DEFLATED
from protocol import ROOT,digest,record

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'artifacts/overnight_physics'))
from check_bundle import browser,LocalHandler,PIXELS,extract


def run(final=False):
    base=ROOT/'reader'
    if final:
        for p in ('native/verified.json','heldout/grade.json','fullstep/summary.json','onpolicy/models/weights_lock.json','onpolicy/confirmation/summary.json','fullstep/duration/summary.json','mature/verified.json'):
            assert (ROOT/p).is_file(),p
    stem='native-credit-reader' if final else 'native-credit-progress'
    output=ROOT/(stem+'.zip');tmp=ROOT/(stem+'.part.zip')
    with ZipFile(tmp,'w',compression=ZIP_DEFLATED,compresslevel=6)as z:
        for p in sorted(base.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(base))
    tmp.replace(output)
    with tempfile.TemporaryDirectory(dir=ROOT,prefix='reader-qa-')as td,tempfile.TemporaryDirectory(dir='/dev/shm',prefix='native-credit-')as profile:
        root=Path(td);extract(output,root)
        source=(root/'data.js').read_text().strip().removeprefix('const experiment = ').removesuffix(';');data=json.loads(source)
        assert all((root/r['image']).is_file()for r in data['pairs'])
        assert (root/'figures/pipeline.pdf').read_bytes().startswith(b'%PDF') and (root/'figures/pipeline.png').stat().st_size>30000
        for name in ['native-return','trained-policies']+(['mature-replication'] if data.get('replication_rrd') else []):
            location=root/'recordings'/(name+'.rrd')
            receipt=json.loads((root/'recordings'/(name+'.json')).read_text())
            assert digest(location)==receipt.get('archive',receipt.get('sha256'))
            subprocess.run([shutil.which('rerun') or str(Path(sys.executable).with_name('rerun')),'rrd','verify',str(location)],check=True)
        server=ThreadingHTTPServer(('127.0.0.1',0),partial(LocalHandler,directory=str(root)))
        th=Thread(target=server.serve_forever,daemon=True);th.start();url=f'http://127.0.0.1:{server.server_port}/'
        inspected=[]
        try:
            with browser(Path(profile))as c:
                c.go((root/'index.html').as_uri());assert c.evaluate('experiment.pairs.length')==len(data['pairs'])
                c.go(url+'index.html')
                for population in data['stats']:
                    for group in ('early','late'):
                        result=c.evaluate("""(async()=>{"""+PIXELS+"""const s=document.getElementById('split'),k=document.getElementById('kind');s.value="""+json.dumps(population)+""";k.value="""+json.dumps(group)+""";updateCases();if(!cur)return null;await img.decode();document.getElementById('time').value=Math.min(cur.steps[0],cur.steps[1],Math.max(0,cur.delay+20));draw();return {id:cur.id,hashes:Array.from(document.querySelectorAll('#images canvas'),photo),label:document.querySelector('#photo').textContent}})()""")
                        if result:inspected.append(result)
                for page in ['live','complete-updates']:
                    if not(root/page/'index.html').is_file():continue
                    c.go(url+page+'/index.html')
                    n=c.evaluate('trials.length');assert n>0
                    for i in sorted({0,n-1}):
                        result=c.evaluate("""(async()=>{"""+PIXELS+"""document.querySelector('#case').value="""+str(i)+""";select();await im.decode();document.querySelector('#time').value=Math.min(50,Math.max(...ep.arms.map(r=>r.steps)));draw();return {id:ep.id,hashes:Array.from(document.querySelectorAll('.pair canvas'),photo),panels:Array.from(document.querySelectorAll('.result'),r=>r.textContent)}})()""")
                        inspected.append(dict(page=page,**result))
                for gallery,number,true_prefix in [('reserved',data.get('reserved',0),'new_return_'),('mature',data.get('mature_gallery',0),'true_'),('replication',data.get('replication_gallery',0),'true_')]:
                    if not number:continue
                    c.go(url+gallery+'/index.html')
                    assert c.evaluate('study.episodes.length')==number
                    for index,mode in ((0,'direct'),(number-1,'turn')):
                        selected=['masked_'+mode,true_prefix+mode]
                        if gallery=='replication' and mode=='turn' and c.evaluate("study.arms.includes('reciprocal_turn')"):
                            selected=['true_turn','reciprocal_turn']
                        command="""(async()=>{"""+PIXELS+"""$('case').value="""+str(index)+""";choose();
                        [cards[0].sel.value,cards[1].sel.value]="""+json.dumps(selected)+""";await image.decode();
                        $('time').value=firstDifferent()??25;draw();return {id:ep.id,mode:cards.map(v=>v.sel.value),
                        hashes:cards.flatMap(v=>v.canvases.map(photo)),captions:cards.map(v=>v.status.textContent)}})()"""
                        inspected.append(dict(page=gallery,**c.evaluate(command)))
                if data.get('replication_gallery'):
                    c.go(url+'index.html')
                    examples=c.evaluate("Array.from(document.querySelectorAll('#repeatevents a'),a=>a.href)")
                    assert len(examples)==sum(bool(r['first_sorted_example'])for r in data['replication_events']['groups'].values())
                    for link in examples:
                        c.go(link)
                        selected=c.evaluate("({case:ep.id,left:cards[0].sel.value,right:cards[1].sel.value})")
                        assert selected['case'] in link and selected['left']=='true_turn' and selected['right']=='reciprocal_turn'
                assert not c.errors and not c.http_failures,(c.errors,c.http_failures)
                external=[u for u in c.requests if u.startswith(('http:','https:')) and not u.startswith(url)]
                assert not external,external
        finally:server.shutdown();th.join()
    record(ROOT/(stem+'.qa.json'),dict(archive=digest(output),bytes=output.stat().st_size,stage='complete' if final else 'progress',
        physical_pairs=len(data['pairs']),primary_live_cases=data.get('live',0),genuine_live_cases=data.get('full_live',0),reserved_live_cases=data.get('reserved',0),mature_live_cases=data.get('mature_gallery',0),replication_live_cases=data.get('replication_gallery',0),
        camera_checks=inspected,chromium_errors=[],external_assets=[]))
    print(output,output.stat().st_size,len(inspected),'paired browser inspections')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--final',action='store_true');run(p.parse_args().final)
