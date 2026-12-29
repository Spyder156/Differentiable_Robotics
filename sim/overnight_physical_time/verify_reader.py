"""Exercise the offline artifact locally, including canvas rendering and timeline controls."""
import base64,json,subprocess,tempfile,time,urllib.request
from pathlib import Path
import sys,websocket


def run(root,full):
    qa=root/'local_qa';qa.mkdir(exist_ok=True)
    mode='complete' if full else 'geometry';page=root/'reader'/('index.html' if full else 'geometry.html')
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='physical-time-reader-') as profile:
        proc=subprocess.Popen(['google-chrome-stable','--headless=new','--disable-gpu','--disable-background-networking','--no-first-run','--remote-debugging-address=127.0.0.1','--remote-debugging-port=0','--window-size=1420,1120','--user-data-dir='+profile,page.as_uri()],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            fp=Path(profile)/'DevToolsActivePort'
            for _ in range(100):
                if fp.exists():break
                time.sleep(.1)
            port=fp.read_text().splitlines()[0];tabs=json.load(urllib.request.urlopen('http://127.0.0.1:'+port+'/json/list'))
            url=next(t['webSocketDebuggerUrl'] for t in tabs if t['type']=='page');ws=websocket.create_connection(url,timeout=20,suppress_origin=True);serial=0
            def command(method,params):
                nonlocal serial;serial+=1;ws.send(json.dumps(dict(id=serial,method=method,params=params)))
                while True:
                    v=json.loads(ws.recv())
                    if v.get('id')==serial:assert 'error' not in v,v;return v['result']
            def ev(expr):
                a=command('Runtime.evaluate',dict(expression=expr,returnByValue=True));assert 'exceptionDetails' not in a,a;return a['result'].get('value')
            def ready(expr):
                for _ in range(150):
                    if ev(expr):return
                    time.sleep(.12)
                raise RuntimeError('Reader timed out: '+expr)
            ready("document.readyState==='complete'&&document.querySelector('#case')?.options.length===80&&document.querySelector('#bend').textContent.length>0")
            n=ev("window.trajectoryGeometry.cases.length");assert n==80
            def snapshot(idname):
                time.sleep(.25);d=command('Page.captureScreenshot',{'format':'png','fromSurface':True});(qa/(idname+'.png')).write_bytes(base64.b64decode(d['data']))
            # Exercise every real tape, both time endpoints and every distinct encoding.
            checks=ev("""(()=>{let n=0;for(let i=0;i<80;i++){el('case').value=i;resetGeo();for(let v=0;v<5;v++){el('view').value=v;el('geoR').value=0;drawGeo();if(!Number.isFinite(+el('bend').textContent))throw Error('bad bend');el('geoR').value=el('geoR').max;drawGeo();n++;}}return n;})()""")
            ev("el('case').value=0;resetGeo();el('view').value=1;drawGeo();el('geometry').scrollIntoView();true")
            ready("imgs.get(el('geoCam').dataset.sprite.split('#')[0])?.naturalWidth>0");snapshot('startup_geometry')
            ev("el('geoR').value=Math.min(24,+el('geoR').max);el('view').value=3;drawGeo();true");snapshot('natural_geometry')
            if full:
                ev("el('physics').scrollIntoView();el('rollcase').value=0;resetRoll();el('rollR').value=60;drawRoll();true")
                ready("['cama','camb'].every(k=>imgs.get(el(k).dataset.sprite.split('#')[0])?.naturalWidth>0)")
                snapshot('native_comparison');assert ev("el('endpoints').rows.length")>=13;assert ev("Object.keys(nativeReplays).length")==80
                count=ev("Object.values(nativeReplays).reduce((a,v)=>a+Object.keys(v).length,0)");assert count==640
                command('Page.navigate',{'url':(root/'reader/fresh.html').as_uri()})
                ready("document.readyState==='complete'&&document.querySelector('#scene')?.options.length===40&&document.querySelector('#clock').textContent.length>0")
                fresh_count=ev("(()=>{let n=0;for(let i=0;i<40;i++){el('scene').selectedIndex=i;reset();el('time').value=el('time').max;draw();n+=arms.length;}return n;})()");assert fresh_count==120
                ev("el('scene').selectedIndex=0;reset();el('time').value=Math.min(72,+el('time').max);draw();true")
                ready("arms.every(s=>imageCache.get(el('cam'+s).dataset.stamp.split('#')[0])?.naturalWidth>0)")
                snapshot('fresh_three_way')
                command('Page.navigate',{'url':(root/'reader/direct.html').as_uri()})
                ready("document.readyState==='complete'&&document.querySelector('#scene')?.options.length===40&&document.querySelector('#camdirect_fixed')?.dataset.stamp")
                direct_count=ev("(()=>{let n=0;for(let i=0;i<40;i++){el('scene').selectedIndex=i;reset();el('time').value=el('time').max;draw();n+=arms.length;}return n;})()");assert direct_count==120
                ev("el('scene').selectedIndex=0;reset();el('time').value=Math.min(64,+el('time').max);draw();true")
                ready("arms.every(s=>imageCache.get(el('cam'+s).dataset.stamp.split('#')[0])?.naturalWidth>0)")
                snapshot('fixed_cadence_training')
            receipt=dict(mode=mode,geometry_cases=n,interactive_encoding_checks=checks,main_result_table=full,native_replay_cells=count if full else 0,fresh_native_replay_cells=fresh_count if full else 0,same_cadence_training_replay_cells=direct_count if full else 0)
            (qa/(mode+'_verification.json')).write_text(json.dumps(receipt,indent=2)+'\n');print(receipt,flush=True);ws.close()
        finally:
            proc.terminate();proc.wait(timeout=12)
if __name__=='__main__':run(Path(sys.argv[1]),'--complete' in sys.argv)
