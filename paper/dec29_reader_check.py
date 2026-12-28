"""Check the two local camera readers and their real frame transitions in Chrome."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import time
from urllib.request import urlopen

import websocket

def check(root):
    results={}
    with tempfile.TemporaryDirectory(dir=root/'dec29_joint_pixels',prefix='reader-check-',ignore_cleanup_errors=True) as profile:
        proc=subprocess.Popen(['google-chrome','--headless=new','--no-sandbox','--disable-gpu','--disable-dev-shm-usage','--disable-background-networking',
                 '--remote-debugging-port=0','--user-data-dir='+profile,'about:blank'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            portfile=Path(profile)/'DevToolsActivePort'
            for _ in range(80):
                if portfile.exists():break
                time.sleep(.1)
            port=int(portfile.read_text().splitlines()[0])
            tab=next(t for t in json.load(urlopen(f'http://127.0.0.1:{port}/json/list')) if t['type']=='page')
            ws=websocket.create_connection(tab['webSocketDebuggerUrl'],suppress_origin=True,timeout=20);seq=0
            def call(method,params):
                nonlocal seq
                seq+=1;ws.send(json.dumps(dict(id=seq,method=method,params=params)))
                while True:
                    msg=json.loads(ws.recv())
                    if msg.get('id')==seq:
                        if 'error' in msg:raise ValueError(msg['error'])
                        return msg['result']
            for path,imgs in [('dec29-study.html','#films img'),('dec29_joint_pixels/features.html','figure img')]:
                page=root/path;call('Page.navigate',dict(url=page.as_uri()))
                script="""(async()=>{const delay=ms=>new Promise(ok=>setTimeout(ok,ms));const g=id=>document.getElementById(id);
                  for(let n=0;n<100&&(!g('case')||!document.querySelector('SELECTOR'));n++)await delay(30);
                  const select=g('case'),slider=g('tick');select.selectedIndex=select.options.length-1;select.dispatchEvent(new Event('change'));
                  const im=()=>[...document.querySelectorAll('SELECTOR')];await Promise.all(im().map(i=>i.decode()));
                  const old=im().map(i=>i.src);slider.value=slider.max;slider.dispatchEvent(new Event('input'));
                  await Promise.all(im().map(i=>i.decode()));return {options:select.length,decoded:im().map(i=>i.naturalWidth),
                    last_tick:+slider.value,changed:im().some((i,k)=>i.src!==old[k]),badLinks:[...document.links].filter(a=>a.getAttribute('href')==='').length};
                  })()""".replace('SELECTOR',imgs)
                info=call('Runtime.evaluate',dict(expression=script,awaitPromise=True,returnByValue=True))
                if 'exceptionDetails' in info:raise ValueError(info['exceptionDetails'])
                value=info['result']['value']
                if not(value['options'] and len(value['decoded'])==3 and min(value['decoded'])>0 and value['last_tick']>0 and value['changed'] and not value['badLinks']):
                    raise ValueError(value)
                results[path]=value
            ws.close()
        finally:
            proc.terminate();proc.wait(timeout=15)
    (root/'dec29_joint_pixels/reader_check.json').write_text(json.dumps(results,indent=2))
    print(results)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);check(p.parse_args().root.resolve())
