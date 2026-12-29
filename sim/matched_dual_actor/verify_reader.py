"""Check both real camera decodes and the time/actor/trajectory controls in Chrome."""
import argparse
import base64
import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen

import websocket


def verify(root):
    page=(root/'replay.html').resolve()
    with tempfile.TemporaryDirectory(dir=root,prefix='viewer-test-',ignore_cleanup_errors=True) as tmp:
        proc=subprocess.Popen(['google-chrome','--headless=new','--disable-gpu','--no-sandbox','--disable-background-networking',
            '--disable-dev-shm-usage','--remote-debugging-port=0','--window-size=1400,1080','--user-data-dir='+tmp,'about:blank'],
            stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            port=Path(tmp)/'DevToolsActivePort'
            for _ in range(100):
                if port.is_file():break
                time.sleep(.05)
            addr='http://127.0.0.1:'+port.read_text().splitlines()[0]
            tab=next(row for row in json.load(urlopen(addr+'/json/list')) if row['type']=='page')
            ws=websocket.create_connection(tab['webSocketDebuggerUrl'],suppress_origin=True)
            seq=0
            def command(method,params):
                nonlocal seq
                seq+=1;ws.send(json.dumps({'id':seq,'method':method,'params':params}))
                while True:
                    row=json.loads(ws.recv())
                    if row.get('id')==seq:
                        assert 'error' not in row,row
                        return row['result']
            command('Page.navigate',{'url':page.as_uri()})
            code="""(async()=>{const el=x=>document.getElementById(x);if(!el('front')||!el('front').src)return null;
            const old=el('front').src;el('slider').value=12;el('slider').dispatchEvent(new Event('input'));
            await Promise.all([el('front').decode(),el('wrist').decode()]);const a=el('geometry').innerHTML;
            el('view').value='wrist';el('view').dispatchEvent(new Event('change'));el('mode').value='direct';el('mode').dispatchEvent(new Event('change'));
            const b=el('geometry').innerHTML;return {decoded:el('front').naturalWidth>0&&el('wrist').naturalWidth>0,
            changed:el('front').src!==old,differentViews:el('front').src!==el('wrist').src,featureSwitch:a!==b,tick:el('tick').textContent,
            policy:el('mode').value,stats:el('stats').children.length,trainingRegimes:el('regime').options.length};})()"""
            for _ in range(60):
                r=command('Runtime.evaluate',{'expression':code,'awaitPromise':True,'returnByValue':True})
                if r.get('result',{}).get('value'):break
                time.sleep(.1)
            val=r['result']['value']
            assert all(val[k] for k in ('decoded','changed','differentViews','featureSwitch')) and val['stats']==3 and 'Frame 12' in val['tick']
            png=base64.b64decode(command('Page.captureScreenshot',{'format':'png'})['data'])
            (root/'reader_browser.png').write_bytes(png)
            (root/'reader_verified.json').write_text(json.dumps({'sha256':hashlib.sha256(page.read_bytes()).hexdigest(),'checks':val},indent=2))
            ws.close()
        finally:
            proc.terminate();proc.wait(timeout=15)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);verify(p.parse_args().root)
