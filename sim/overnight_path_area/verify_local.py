"""Replay the sealed ridge functions on the HDD and test the native-film reader."""
import argparse
import base64
import json
from pathlib import Path
import subprocess
import tempfile
import time
import urllib.request
from zipfile import ZipFile,ZIP_DEFLATED

import numpy as np
import websocket
from geometry import algebra,predict,read,save,sha
from report import render
from score import run as score_physical


def browser(root):
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        url=(root/'report/index.html').as_uri()
        proc=subprocess.Popen(['google-chrome','--headless=new','--no-sandbox','--disable-gpu',
            '--disable-background-networking','--no-first-run','--remote-allow-origins=*',
            '--remote-debugging-port=0','--window-size=1400,1000','--user-data-dir='+tmp,url],
            stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            f=Path(tmp)/'DevToolsActivePort'
            for _ in range(100):
                if f.exists():break
                time.sleep(.1)
            tabs=json.load(urllib.request.urlopen('http://127.0.0.1:'+f.read_text().splitlines()[0]+'/json/list'))
            ws=websocket.create_connection(next(t['webSocketDebuggerUrl'] for t in tabs if t['url']==url),suppress_origin=True,timeout=12)
            n=0
            def cmd(k,p):
                nonlocal n
                n+=1;ws.send(json.dumps(dict(id=n,method=k,params=p)))
                while True:
                    v=json.loads(ws.recv())
                    if v.get('id')==n:return v['result']
            def js(expr):
                d=cmd('Runtime.evaluate',dict(expression=expr,returnByValue=True));assert 'exceptionDetails' not in d,d
                return d['result'].get('value')
            for _ in range(100):
                if js("document.readyState==='complete' && document.querySelectorAll('option').length===2"):break
                time.sleep(.1)
            pics=[]
            for episode in (0,1):
                js(f"scene.value={episode};time.value=0;draw()")
                assert js("e('readout').textContent.includes('first full history')")
                js("time.value=19;draw()")
                for _ in range(60):
                    if js("e('frame').naturalWidth>0"):break
                    time.sleep(.1)
                d=js("""({scene:scene.selectedOptions[0].text,title:e('title').textContent,width:e('frame').naturalWidth,
                   steps:e('counter').textContent,summary:e('readout').textContent,
                   plane:e('plane').getContext('2d').getImageData(0,0,660,340).data.some(x=>x),
                   links:[...document.links].map(a=>a.getAttribute('href'))})""")
                assert d['steps']=='20' and d['plane'] and d['width'] and 'Signed area' in d['summary']
                assert all((root/'report'/x).is_file() for x in d['links']);pics.append(d)
            png=cmd('Page.captureScreenshot',dict(format='png'))
            (root/'report/preview.png').write_bytes(base64.b64decode(png['data']));ws.close()
            return pics
        finally:proc.terminate();proc.wait(timeout=15)


def verify(root):
    receipt=read(root/'verified.json');assert all(sha(root/k)==h for k,h in receipt.items())
    historical=root.parent/'recovery_credit';rep=root.parent/'recovery_replication'
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        independent=Path(tmp)
        for k in receipt:
            if k not in ('source_results.json','fresh_results.json'):(independent/k).symlink_to(root/k)
        score_physical(independent,'source',historical/'goals.json',historical/'rows.json')
        score_physical(independent,'fresh',rep/'native_goals.json',rep/'sensor_rows.json')
        for k in ('source_results.json','fresh_results.json','verified.json'):
            assert sha(independent/k)==sha(root/k),k
    assert algebra()['static']
    src=read(root/'fit_lock.json');fresh=read(root/'fresh_lock.json');assert fresh['fit_lock']==sha(root/'fit_lock.json')
    assert src['weights']==fresh['weights']; maxerr=0.;replays=0
    for part in ('source','fresh'):
        lock=src if part=='source' else fresh;out=read(root/(part+'_decisions.json'))
        emit=read(root/(part+'_emissions.json'))
        assert sha(root/(part+'_paths.npz'))==lock['paths']==emit['paths']
        with np.load(root/(part+'_paths.npz')) as hist:
            for tag,d in src['weights'].items():
                w=root/'models'/(tag+'.npz');assert sha(w)==d
                with np.load(w) as model:
                    actual=predict(model,hist[tag]);typ,seed=tag.split('_');i=(11,22,33).index(int(seed))
                    for k,s in actual.items():
                        saved=out['models'][typ+'_'+k]['seed_predictions'][i]
                        err=float(np.max(np.abs(s-saved)));assert err<1e-8,(part,typ,seed,k,err)
                        maxerr=max(maxerr,err);replays+=len(s)
        for row in out['models'].values():
            ensemble=np.mean(row['seed_predictions'],axis=0)
            assert np.allclose(ensemble,row['prediction'],atol=1e-12) and np.array_equal(ensemble>0,row['positive'])
            assert np.array_equal(ensemble>row['threshold'],row['source_median'])
    render(root);views=browser(root)
    files=['report/index.html','report/preview.png','protocol.json','algebra.json','fit_lock.json','fresh_lock.json',
           'source_results.json','fresh_results.json','verified.json','source_decisions.json','fresh_decisions.json']
    dest=root/'path-area-reader.zip'
    with ZipFile(dest,'w',ZIP_DEFLATED,compresslevel=4) as archive:
        for f in files:archive.write(root/f,'path-area/'+f)
    with tempfile.TemporaryDirectory(dir=root) as d:
        with ZipFile(dest) as archive:archive.extractall(d)
        node=Path(d)/'path-area'
        assert all(sha(node/f)==sha(root/f) for f in files);assert browser(node)==views
    save(root/'delivery.json',dict(fresh_physical_cases=90,historical_cases=180,calibration=60,independent_scalar_replays=replays,
        paired_scores_reproduced=True,peer_physical_receipt=sha(rep/'pair_release.json'),
        abs_error=maxerr,clean_archive_browser=True,archive=sha(dest),archive_bytes=dest.stat().st_size,views=views))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);verify(p.parse_args().root)
