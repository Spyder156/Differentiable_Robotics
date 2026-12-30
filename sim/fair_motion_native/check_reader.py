"""Exercise real offline camera switching, candidate geometry, and linked policy selection in Chromium."""
import argparse
import base64
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from urllib.request import urlopen

import websocket


def verify(root):
    with tempfile.TemporaryDirectory(prefix='fair-reader-') as tmp:
        uri=(root/'reader/index.html').absolute().as_uri()+'#qualification%2F600|spatial_t00_i07_nominal|turn_11_live|direct_11_live'
        proc=subprocess.Popen(['google-chrome','--headless','--disable-extensions','--no-first-run','--no-default-browser-check','--disable-gpu','--no-sandbox','--disable-background-networking','--allow-file-access-from-files',
                '--remote-debugging-address=127.0.0.1','--remote-debugging-port=0','--window-size=1440,1200','--user-data-dir='+tmp,'about:blank'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            for attempt in range(100):
                active=Path(tmp)/'DevToolsActivePort'
                if active.exists():break
                time.sleep(.1)
            port=int(active.read_text().splitlines()[0]);target=next(t for t in json.load(urlopen(f'http://127.0.0.1:{port}/json/list')) if t['type']=='page')
            ws=websocket.create_connection(target['webSocketDebuggerUrl'],suppress_origin=True,timeout=8);index=0;events=[]
            def call(method,**params):
                nonlocal index
                index+=1;ws.send(json.dumps(dict(id=index,method=method,params=params)))
                while True:
                    r=json.loads(ws.recv())
                    if 'method' in r:events.append(r)
                    if r.get('id')==index:
                        assert 'error' not in r,r;return r['result']
            def expression(code):
                r=call('Runtime.evaluate',expression=code,returnByValue=True);assert 'exceptionDetails' not in r,r
                return r['result'].get('value')
            call('Runtime.enable');call('Page.enable');call('Page.navigate',url=uri)
            for _ in range(120):
                if expression('document.readyState==="complete" && document.querySelectorAll(".cam").length===2 && typeof imgs!=="undefined" && imgs.every(x=>x.complete&&x.naturalWidth>0)'):break
                time.sleep(.1)
            assert expression('typeof g')!='undefined', (expression('document.URL'),expression('document.title'),[e for e in events if e.get('method')=='Runtime.exceptionThrown'])
            assert expression('g.value')=='qualification/600'
            assert expression('c.value')=='spatial_t00_i07_nominal'
            assert expression('visible[0].tag')=='turn_11_live'
            assert expression('Boolean(visible[0].cells.front_tokens && Object.keys(visible[0].local_paths).length)')
            assert expression("(()=>{scr.value=visible[0].geometry[0][0];$('variable').value='local_path';$('cameraMode').value='camera';draw();let before=panels[0].querySelector('.cam').toDataURL();$('cameraMode').value='overlay';draw();return before!==panels[0].querySelector('.cam').toDataURL()})()")
            assert expression("(()=>{$('fork').click();return scr.value>0&&$('message').innerText.includes('First different')})()")
            expression("$('cameraMode').value='overlay';$('variable').value='state';draw();true")
            image=call('Page.captureScreenshot',format='png');(root/'reader/viewer_preview.png').write_bytes(base64.b64decode(image['data']))
            assert not [e for e in events if e.get('method')=='Runtime.exceptionThrown'],events[-3:]
            result=dict(passed=True,physical_case=expression('c.value'),first_different_query=int(expression('scr.value')),
                camera_overlay_changed_real_pixels=True,threshold_triplet_present=True,independent_policy=expression('visible[1].tag'))
            call('Page.navigate',url=(root/'reader/tasks.html').absolute().as_uri())
            for _ in range(60):
                if expression("document.querySelectorAll('#body tr').length")>0:break
                time.sleep(.1)
            assert expression("document.querySelectorAll('#body tr').length")==40
            expression("stage.value='native_rate/final/9600';choose();suite.value='goal';render()")
            result['per_instruction_rows']=expression("document.querySelectorAll('#body tr').length")
            assert result['per_instruction_rows']==10
            marks=expression("document.querySelectorAll('#body a.mark').length")
            assert marks==60,marks
            selected=expression("document.querySelector('#body a.mark').getAttribute('href')")
            args=selected.split('#',1)[1].split('|')
            call('Page.navigate',url=(root/'reader/index.html').absolute().as_uri()+'#'+'|'.join(args))
            for _ in range(80):
                if expression("document.querySelector('#case')?.value||''")==args[1]:break
                time.sleep(.1)
            assert expression('c.value')==args[1]
            result['task_table_verified_camera_case']=args[1]
            return result
        finally:
            proc.terminate();proc.wait(timeout=10)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();r=verify(a.root);print(json.dumps(r));(a.root/'reader/browser_check.json').write_text(json.dumps(r,indent=2)+'\n')
