"""Independently score HDD data and exercise the portable camera reader in Chrome."""
import argparse
import base64
import json
from pathlib import Path
import subprocess
import tempfile
import time
import urllib.request
import zipfile

import websocket
from report import render
from score import read, save, score, sha


def browser(root):
    url=(root/'report/index.html').as_uri()
    with tempfile.TemporaryDirectory(dir=root) as dp:
        proc=subprocess.Popen(['google-chrome','--headless=new','--no-sandbox','--disable-gpu',
            '--disable-background-networking','--no-first-run','--remote-allow-origins=*',
            '--user-data-dir='+dp,'--remote-debugging-port=0','--window-size=1400,950',url],
            stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            port=Path(dp)/'DevToolsActivePort'
            for _ in range(100):
                if port.exists():break
                time.sleep(.1)
            tabs=json.load(urllib.request.urlopen('http://127.0.0.1:'+port.read_text().splitlines()[0]+'/json/list'))
            ws=websocket.create_connection(next(t['webSocketDebuggerUrl'] for t in tabs if t['url']==url),
                                           suppress_origin=True,timeout=15)
            seq=0
            def command(method,params):
                nonlocal seq
                seq+=1;ws.send(json.dumps(dict(id=seq,method=method,params=params)))
                while True:
                    result=json.loads(ws.recv())
                    if result.get('id')==seq:return result['result']
            def js(expr):
                res=command('Runtime.evaluate',dict(expression=expr,returnByValue=True))
                assert 'exceptionDetails' not in res,res
                return res['result'].get('value')
            for _ in range(120):
                if js("document.readyState==='complete' && document.querySelectorAll('.slot').length===44"):break
                time.sleep(.1)
            records=[]
            for figure in (0,1):
                js(f"scene.value={figure};reset();tick.value=21;draw()")
                for _ in range(60):
                    if js("[...document.images].every(x=>x.complete&&x.naturalWidth>0)"):break
                    time.sleep(.08)
                res=js("""({imgs:[...document.images].filter(x=>x.naturalWidth>0).length,
                    slots:document.querySelectorAll('.slot').length,
                    selected:[...document.querySelectorAll('main article')].map(x=>x.querySelectorAll('.on').length),
                    goal:scene.selectedOptions[0].text, time:el('status').textContent,
                    links:[...document.links].map(x=>x.getAttribute('href'))})""")
                assert res['imgs']==4 and res['slots']==44 and res['selected']==[11,0,3,3] and res['time']=='21'
                assert all((root/'report'/p).is_file() for p in res['links'])
                records.append(res)
            shot=command('Page.captureScreenshot',{'format':'png'})
            (root/'report/preview.png').write_bytes(base64.b64decode(shot['data']));ws.close()
            return records
        finally:proc.terminate();proc.wait(timeout=15)


def verify(root):
    names=('scores.json','episode_digests.json','verified.json')
    with tempfile.TemporaryDirectory(dir=root.parent) as td:
        independent=Path(td)
        for name in ('native','native.complete','protocol.json','donors','donor_masks.json','parity.json','models'):
            (independent/name).symlink_to(root/name)
        (independent/'inputs').symlink_to(root.parent/'inputs')
        score(independent)
        for name in names:
            assert sha(root/name)==sha(independent/name),name
    render(root)
    tested=browser(root)
    files=('report/index.html','report/preview.png','scores.json','episode_digests.json','verified.json','protocol.json','parity.json')
    archive=root/'attention-recall-reader.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as pack:
        for name in files:pack.write(root/name,'attention-recall/'+name)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        with zipfile.ZipFile(archive) as pack:pack.extractall(temp)
        fresh=Path(temp)/'attention-recall'
        assert all(sha(fresh/path)==sha(root/path) for path in files)
        assert browser(fresh)==tested
    save(root/'local_verification.json',dict(native_paths=len(read(root/'episode_digests.json')),
         independent_scores=True,matching_json_hashes={k:sha(root/k) for k in names},browser=tested,
         fresh_archive=True,archive=sha(archive),archive_bytes=archive.stat().st_size))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);verify(p.parse_args().root)
