"""Exercise the actual offline controls in Chrome and verify decoded camera frames."""
import argparse
import base64
import json
from pathlib import Path
import subprocess
import tempfile
import time
from urllib.request import urlopen
import websocket


def gallery_test(panel,tick_id='tick'):
    return """(async()=>{
        const field = id => document.getElementById(id);
        const image = () => document.querySelector('#PANEL img');
        const wait = () => new Promise(resolve => setTimeout(resolve, 40));
        for(let i=0; !image() && i<150; i++) await wait();
        const previous = image().src;
        const select = field('case');
        select.selectedIndex = select.options.length - 1;
        select.dispatchEvent(new Event('change'));
        for(let i=0; image().src===previous && i<150; i++) await wait();
        const changed = image().src !== previous;
        const tick = field('TICK_ID');
        tick.value = tick.max;
        tick.dispatchEvent(new Event('input'));
        const frames = [...document.querySelectorAll('#PANEL img')];
        await Promise.all(frames.map(f => f.decode()));
        return {cases:select.options.length, changed, frames:frames.length,
                decoded:frames.every(f => f.naturalWidth > 0)};
    })()""".replace('PANEL',panel).replace('TICK_ID',tick_id)


def check(h):
    out=h/'dec28_clock';rows={}
    with tempfile.TemporaryDirectory(prefix='browser-verification-',dir=out,ignore_cleanup_errors=True) as prof:
        process=subprocess.Popen(['google-chrome','--headless=new','--disable-gpu','--disable-dev-shm-usage','--disable-background-networking',
                                  '--no-sandbox','--remote-debugging-port=0','--remote-allow-origins=http://localhost','--window-size=1280,840',
                                  '--user-data-dir='+prof,'about:blank'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            port_file=Path(prof)/'DevToolsActivePort'
            for _ in range(100):
                if port_file.exists():break
                time.sleep(.1)
            port=int(port_file.read_text().splitlines()[0])
            tab=next(x for x in json.load(urlopen(f'http://127.0.0.1:{port}/json/list')) if x['type']=='page')
            ws=websocket.create_connection(tab['webSocketDebuggerUrl'],suppress_origin=True,timeout=15);i=0
            def call(m,params=None):
                nonlocal i
                i+=1;ws.send(json.dumps(dict(id=i,method=m,params=params or {})))
                while True:
                    msg=json.loads(ws.recv())
                    if msg.get('id')==i:
                        if 'error' in msg:raise RuntimeError(msg['error'])
                        return msg['result']
            def js(s):
                r=call('Runtime.evaluate',dict(expression=s,returnByValue=True,awaitPromise=True))
                if 'exceptionDetails' in r:raise RuntimeError(r['exceptionDetails'])
                return r['result'].get('value')
            galleries=[('dec28_servo/index.html',gallery_test('tiles'))]
            if (h/'dec28_servo/switches/index.html').is_file():
                galleries.append(('dec28_servo/switches/index.html',gallery_test('frames')))
            if (h/'dec28_straight/paired_camera/index.html').is_file():
                galleries.append(('dec28_straight/paired_camera/index.html',gallery_test('frames','time')))
            for filename,script in galleries+[
                ('dec28-study.html','({headings:document.querySelectorAll("h2").length,images:[...document.images].every(i=>i.complete&&i.naturalWidth>0)})'),
                ('dec28-geometry.html','(()=>{const r=document.getElementById("range");r.value=13;r.dispatchEvent(new Event("input"));return {tick:document.getElementById("tick").textContent,canvases:document.querySelectorAll("canvas").length,camera:document.getElementById("rgb").src.startsWith("data:image")}})()'),
                ('dec28-forks/index.html',"""(async()=>{const id=k=>document.getElementById(k);id('better').click();for(let i=0;i<100;i++){await new Promise(r=>setTimeout(r,50));if(data&&data.key===id('case').value)break}const s=id('scrub');s.value=s.max;s.dispatchEvent(new Event('input'));id('view').value='wrist';id('view').dispatchEvent(new Event('change'));await Promise.all([...document.querySelectorAll('article img')].map(x=>x.decode()));return {cases:id('case').options.length,panels:document.querySelectorAll('article img').length,decoded:[...document.querySelectorAll('article img')].every(x=>x.naturalWidth>0),timeOK:+id('t').textContent===+s.max,hasSuccess:!id('better').disabled}})()"""),
                ('dec28_straight/turn_transfer/index.html',"""(async()=>{const e=document.getElementById('encoder'),c=document.getElementById('cmd');e.value='dino32';c.selectedIndex=3;c.dispatchEvent(new Event('change'));await Promise.all([...document.images].map(i=>i.decode()));return {images:document.images.length,curves:document.querySelectorAll('svg polyline').length,bend:document.querySelector('article b').textContent.includes('°')}})()"""),
                ('dec28_clock/continuous/viewer/index.html',"""(async()=>{const id=k=>document.getElementById(k);id('case').selectedIndex=5;id('case').dispatchEvent(new Event('change'));for(let i=0;i<150;i++){await new Promise(r=>setTimeout(r,40));if(current&&current.key===id('case').value)break}id('goal').selectedIndex=10;id('goal').dispatchEvent(new Event('change'));id('mid').click();await Promise.all([...document.images].map(x=>x.decode()));return {cases:id('case').options.length,goals:id('goal').options.length,images:[...document.images].every(x=>x.naturalWidth>0),selection:id('goal').selectedIndex}})()"""),
                ('dec28_timing_tree/viewer/index.html',"""(async()=>{const el=k=>document.getElementById(k);el('case').selectedIndex=12;el('case').dispatchEvent(new Event('change'));for(let i=0;i<150;i++){await new Promise(r=>setTimeout(r,40));if(current&&current.key===el('case').value)break}el('gate').value='direct';el('gate').dispatchEvent(new Event('change'));el('kind').value='residual';el('kind').dispatchEvent(new Event('change'));await Promise.all([...document.images].map(x=>x.decode()));return {cases:el('case').options.length,chosen:document.querySelectorAll('.chosen').length,branches:el('branches').children.length,decoded:[...document.images].every(x=>x.naturalWidth>0)}})()"""),
                ('dec28-flow.html','(()=>{const s=document.getElementById("case");s.selectedIndex=1;s.dispatchEvent(new Event("change"));const r=document.getElementById("slider");r.value=80;r.dispatchEvent(new Event("input"));return {tick:document.getElementById("time").textContent,cards:document.querySelectorAll("article canvas").length,labels:[...document.querySelectorAll("article small")].map(x=>x.textContent)}})()')]:
                call('Page.navigate',dict(url=(h/filename).as_uri()))
                for _ in range(100):
                    time.sleep(.1)
                    if js('location.href.endsWith('+json.dumps(filename)+')&&document.readyState==="complete"'):break
                info=js(script)
                if filename=='dec28-study.html':assert info['headings']>=7 and info['images']
                elif filename=='dec28_servo/index.html':assert info==dict(cases=72,changed=True,frames=4,decoded=True)
                elif filename=='dec28_servo/switches/index.html':assert info==dict(cases=12,changed=True,frames=3,decoded=True)
                elif 'paired_camera/index' in filename:
                    assert info==dict(cases=156,changed=True,frames=4,decoded=True)
                    if (h/'dec28_straight/paired_camera/cross/summary.json').is_file():
                        seeds=js("""(async()=>{const el=id=>document.getElementById(id);const seed=Object.keys(current.extra)[0];el('fit').value=seed;el('fit').dispatchEvent(new Event('change'));const f=document.querySelectorAll('#frames img')[2];await f.decode();el('geometry').open=true;const photos=[...el('angle-rows').querySelectorAll('img')];await Promise.all(photos.map(x=>x.decode()));return {seed,correct:f.src===current.extra[seed].prediction.frames[3],angles:el('angle-rows').querySelectorAll('svg').length,photos:photos.length}})()""")
                        assert seeds['correct'] and seeds['seed'] in ('11','22','33') and seeds['angles']>=12 and seeds['photos']==3
                        info['switched_fit']=seeds['seed']
                elif filename=='dec28-geometry.html':assert int(info['tick'])>0 and info['canvases']==4 and info['camera']
                elif filename=='dec28-forks/index.html':assert info==dict(cases=24,panels=4,decoded=True,timeOK=True,hasSuccess=True)
                elif 'timing_tree' in filename:assert info==dict(cases=132,chosen=1,branches=5,decoded=True)
                elif 'turn_transfer' in filename:assert info==dict(images=6,curves=2,bend=True)
                elif 'continuous/viewer' in filename:assert info==dict(cases=66,goals=16,images=True,selection=10)
                else:assert info['tick']=='80' and info['cards']==5 and all('Image tick' in x for x in info['labels'])
                rows[filename]=info
            ws.send(json.dumps(dict(id=i+1,method='Browser.close')))
            ws.close()
        finally:
            try:process.wait(timeout=4)
            except subprocess.TimeoutExpired:
                process.terminate();process.wait(timeout=12)
            time.sleep(.4)
    (out/'offline_browser_check.json').write_text(json.dumps(rows,indent=2));print(rows)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('hdd',type=Path);check(ap.parse_args().hdd.resolve())
