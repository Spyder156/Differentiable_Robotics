"""Open the HDD comparison reader in Chromium and verify paired filmed endpoints."""
import base64,json,subprocess,sys,tempfile,time,urllib.request
from pathlib import Path
import websocket
from protocol import save,sha

def run(root):
    with tempfile.TemporaryDirectory(dir=root) as profile:
        proc=subprocess.Popen(['google-chrome','--headless=new','--no-sandbox','--disable-gpu','--disable-background-networking','--remote-allow-origins=*','--remote-debugging-port=0','--window-size=1440,1040','--user-data-dir='+profile,(root/'index.html').as_uri()],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            file=Path(profile)/'DevToolsActivePort'
            for _ in range(200):
                if file.exists():break
                time.sleep(.1)
            port=file.read_text().splitlines()[0]
            tabs=json.load(urllib.request.urlopen('http://127.0.0.1:'+port+'/json/list'))
            ws=websocket.create_connection(next(t['webSocketDebuggerUrl'] for t in tabs if t['url'].startswith('file:')),timeout=20,suppress_origin=True)
            seq=0
            def command(m,p):
                nonlocal seq
                seq+=1;ws.send(json.dumps(dict(id=seq,method=m,params=p)))
                while True:
                    r=json.loads(ws.recv())
                    if r.get('id')==seq:return r['result']
            def ev(s):
                r=command('Runtime.evaluate',dict(expression=s,returnByValue=True));assert 'exceptionDetails' not in r,r;return r['result'].get('value')
            def ready():
                for _ in range(150):
                    if ev("document.body?.dataset.ready==='yes'"):return
                    time.sleep(.1)
                raise RuntimeError('Two native film sheets did not decode')
            ready()
            assert ev("rows.length===576&&q('numbers').tBodies[0].rows.length===6&&q('task').length===16")
            ev("q('task').value='10/9';q('init').value='46';q('seed').value='33';q('lh').value='joint_geometry';q('rh').value='frozen_fixed';refresh();true");ready()
            ev("q('scrub').value=q('scrub').max;draw();true")
            ids=ev("selected.map(r=>r.k)");assert ids==['10_09_46_joint_geometry_33','10_09_46_frozen_fixed_33'],ids
            links=ev("[q('rawL').href,q('rawR').href]");assert all(s.endswith(k+'.npz') for k,s in zip(ids,links))
            ev("q('task').selectedIndex=0;q('init').value='5';q('seed').value='11';q('lh').value='frozen_geometry';q('rh').value='joint_geometry';refresh();true");ready()
            ev("q('scrub').value=72;draw();true");q=command('Page.captureScreenshot',dict(format='png'))
            (root/'browser.png').write_bytes(base64.b64decode(q['data']));ws.close()
        finally:proc.terminate();proc.wait(timeout=15)
    save(root/'browser_receipt.json',dict(matched_final_ids=ids,viewer=sha(root/'index.html'),screenshot=sha(root/'browser.png'),raw_links=links))

if __name__=='__main__':run(Path(sys.argv[1]))
