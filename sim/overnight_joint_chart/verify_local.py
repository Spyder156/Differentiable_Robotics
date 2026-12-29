"""Check all original and charted physical bytes, then exercise the portable figure."""
import argparse
import base64
import json
from pathlib import Path
import subprocess
import tempfile
import time
import urllib.request
from zipfile import ZipFile,ZIP_DEFLATED

import websocket
from report import render
from score import sha,read,save


def inspect(root):
    with tempfile.TemporaryDirectory(dir=root) as mini:
        page=(root/'report/index.html').as_uri()
        process=subprocess.Popen(['google-chrome','--headless=new','--disable-gpu','--no-sandbox',
            '--disable-background-networking','--no-first-run','--remote-allow-origins=*','--remote-debugging-port=0',
            '--user-data-dir='+mini,'--window-size=1450,1050',page],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            endpoint=Path(mini)/'DevToolsActivePort'
            for _ in range(100):
                if endpoint.exists():break
                time.sleep(.1)
            tabs=json.load(urllib.request.urlopen('http://127.0.0.1:'+endpoint.read_text().splitlines()[0]+'/json/list'))
            ws=websocket.create_connection(next(x['webSocketDebuggerUrl'] for x in tabs if x['url']==page),suppress_origin=True,timeout=12)
            serial=0
            def command(method,params):
                nonlocal serial
                serial+=1;ws.send(json.dumps(dict(id=serial,method=method,params=params)))
                while True:
                    value=json.loads(ws.recv())
                    if value.get('id')==serial:return value['result']
            def js(query):
                v=command('Runtime.evaluate',dict(expression=query,returnByValue=True));assert 'exceptionDetails' not in v,v
                return v['result'].get('value')
            for _ in range(100):
                if js("document.readyState==='complete' && document.images.length===4"):break
                time.sleep(.1)
            views=[]
            for case in (0,1):
                js(f"scene.value={case};reset();tick.value=23;draw()")
                for _ in range(100):
                    if js("[...document.images].every(i=>i.naturalWidth)"):break
                    time.sleep(.05)
                v=js("""({goal:scene.selectedOptions[0].text,t:e('t').textContent,
                        images:[...document.images].map(i=>i.naturalWidth),variance:e('coverage').textContent,
                        plot:e('plane').getContext('2d').getImageData(0,0,640,310).data.some(x=>x>0),
                        links:[...document.links].map(a=>a.getAttribute('href'))})""")
                assert v['t']=='23' and len(v['images'])==4 and all(v['images']) and v['plot']
                assert all((root/'report'/p).is_file() for p in v['links']);views.append(v)
            png=command('Page.captureScreenshot',dict(format='png'));(root/'report/preview.png').write_bytes(base64.b64decode(png['data']));ws.close()
            return views
        finally:process.terminate();process.wait(timeout=12)


def verify(root):
    receipt=read(root/'verified.json');filehash=read(root/'paired_file_hashes.json')
    for name,key in (('paired_file_hashes.json','paired_hashes'),('strong_protocol.json','protocol'),
                     ('summary.json','summary'),('case_matrix.json','matrix'),('chart_audit.json','chart_audit')):
        assert sha(root/name)==receipt[key]
    for name,digest in filehash.items():
        stage,path=name.split('/',1);base=root if stage=='charted' else root.parent;assert sha(base/'strong_native'/path)==digest
    for name,digest in receipt['weights'].items():
        stage,tag=name.split('/');base=root if stage=='charted' else root.parent;assert sha(base/'strong_models'/(tag+'.pt'))==digest
    assert len(filehash)==720
    render(root);views=inspect(root)
    files=['report/index.html','report/preview.png','strong_protocol.json','verified.json','summary.json',
           'case_matrix.json','chart_audit.json','paired_file_hashes.json','transfer_results.json','transfer_protocol.json']
    dest=root/'joint-chart-reader.zip'
    with ZipFile(dest,'w',ZIP_DEFLATED,compresslevel=4) as z:
        for f in files:z.write(root/f,'joint-chart/'+f)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        with ZipFile(dest) as z:z.extractall(tmp)
        out=Path(tmp)/'joint-chart'
        assert all(sha(root/f)==sha(out/f) for f in files);assert inspect(out)==views
    save(root/'delivery.json',dict(verified_native=720,new_native=360,trained_weights=6,archive_sha=sha(dest),
                                   archive_bytes=dest.stat().st_size,clean_browser_extraction=True,views=views))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);verify(p.parse_args().root)
