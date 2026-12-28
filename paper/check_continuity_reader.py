"""Open the local reader and exercise real cameras, plan rows, videos and both suites."""
import base64
import json
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen
import websocket

OUT=Path('/media/raghav/HardDrive1/ActionTokenisation/continuity_study')
URL='http://127.0.0.1:8850/'


def main():
    with tempfile.TemporaryDirectory(dir=OUT,ignore_cleanup_errors=True) as profile:
        args=['google-chrome','--headless=new','--no-sandbox','--disable-dev-shm-usage','--disable-gpu',
            '--disable-background-networking','--remote-debugging-port=0','--user-data-dir='+profile,'--window-size=1360,1000',URL]
        proc=subprocess.Popen(args,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            for _ in range(100):
                try:
                    port=(Path(profile)/'DevToolsActivePort').read_text().splitlines()[0]
                    tabs=json.load(urlopen(f'http://127.0.0.1:{port}/json/list',timeout=2))
                    tab=next(x for x in tabs if x['type']=='page' and x['url'].startswith(URL));break
                except (OSError,StopIteration,IndexError):time.sleep(.1)
            else:raise RuntimeError('Could not find the research page in Chrome')
            ws=websocket.create_connection(tab['webSocketDebuggerUrl'],suppress_origin=True,timeout=15)
            seq=0
            def call(method,**params):
                nonlocal seq
                seq+=1;ws.send(json.dumps(dict(id=seq,method=method,params=params)))
                while True:
                    resp=json.loads(ws.recv())
                    if resp.get('id')==seq:
                        if 'error' in resp:raise RuntimeError(resp['error'])
                        return resp.get('result',{})
            def js(code):
                res=call('Runtime.evaluate',expression=code,returnByValue=True,awaitPromise=True)
                if 'exceptionDetails' in res:raise RuntimeError(str(res['exceptionDetails'])[:700])
                return res['result'].get('value')
            def wait(code):
                for _ in range(120):
                    if js(code):return
                    time.sleep(.1)
                raise RuntimeError(code)
            wait("document.querySelector('#seek')?.max>20 && [...document.querySelectorAll('#views img')].every(x=>x.naturalWidth===128)")
            counts=js("({cases:lib.cases.length,longRows:Object.keys(lib.results).length,mediumRows:Object.keys(lib.medium).length})")
            assert counts=={'cases':78,'longRows':9,'mediumRows':8},counts
            before=js("cards[0].imgs[0].src");js("seek.value=48;paint();true")
            assert js("cards[0].imgs[0].src")!=before and 'jaw' in js("cards[0].sensor.textContent")
            wait("[...document.querySelectorAll('video')].every(x=>x.readyState>=1&&x.videoWidth>=900)")
            js("document.querySelector('video').currentTime=4;true")
            wait("document.querySelector('video').readyState>=2")
            js("select.value=lib.cases.find(x=>x.medium).key;loadCase();true")
            wait("!cards.some(c=>c.sel.selectedOptions[0].disabled) && active[0] && !document.querySelector('#error').textContent")
            js("cards[0].sel.value='oriented_geometry';cards[1].sel.value='oriented_unsigned_control';loadCase();true")
            wait("cards[1].sel.value==='oriented_unsigned_control' && cache.has(select.value+'_clean_oriented_unsigned_control') && !pending.size")
            js("seek.value=12;paint();document.querySelector('#watch').scrollIntoView();true")
            assert 'threshold' in js("cards[0].sensor.textContent")
            js("cards[0].sel.value='natural_geo';cards[1].sel.value='release10';loadCase();true")
            wait("cache.has(select.value+'_clean_release10') && cache.has(select.value+'_clean_natural_geo') && !pending.size")
            js("seek.value=20;paint();true")
            assert 'interval' in js("cards[1].goal.textContent")
            js("select.value=lib.cases.find(x=>x.ordinary).key;cards[0].sel.value='ordinary_geometry';cards[1].sel.value='blind_clock';loadCase();true")
            wait("cache.has(select.value+'_clean_ordinary_geometry') && cache.has(select.value+'_clean_blind_clock') && !pending.size")
            js("seek.value=26;paint();true")
            assert 'coin' in js("cards[1].sensor.textContent")
            shot=call('Page.captureScreenshot',format='png')
            (OUT/'viewer.png').write_bytes(base64.b64decode(shot['data']))
            receipt=dict(url=URL,**counts,images=js("[...document.querySelectorAll('#views img')].map(x=>x.naturalWidth)"),
                videos=js("[...document.querySelectorAll('video')].map(x=>[x.videoWidth,x.duration])"),
                current=js("cards.map(x=>x.sensor.textContent)"),naturalRows=js("document.querySelectorAll('#naturalRows tr').length"))
            assert receipt['naturalRows']==6 and all(w==128 for w in receipt['images'])
            (OUT/'browser_verification.json').write_text(json.dumps(receipt,indent=2))
            print(receipt)
        finally:
            proc.terminate();proc.wait(timeout=15)


if __name__=='__main__':main()
