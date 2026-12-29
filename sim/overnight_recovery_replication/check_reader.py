"""Validate all real external/wrist recovery replays and every selectable comparison in Chrome."""
import base64,json,subprocess,sys,tempfile,time,urllib.request
from pathlib import Path
import websocket

def check(root):
    qa=root/'reader/qa';qa.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='recovery-window-',dir='/dev/shm') as prof:
        browser=subprocess.Popen(['google-chrome-stable','--headless=new','--disable-gpu','--disable-background-networking','--no-first-run','--remote-debugging-address=127.0.0.1','--remote-debugging-port=0','--window-size=1420,1040','--user-data-dir='+prof,(root/'reader/index.html').as_uri()],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            endpoint=Path(prof)/'DevToolsActivePort'
            for _ in range(120):
                if endpoint.exists():break
                time.sleep(.1)
            port=endpoint.read_text().splitlines()[0];tabs=json.load(urllib.request.urlopen('http://localhost:'+port+'/json/list'));ws=websocket.create_connection(next(t['webSocketDebuggerUrl'] for t in tabs if t['type']=='page'),timeout=60,suppress_origin=True);serial=0
            def cmd(method,params):
                nonlocal serial;serial+=1;ws.send(json.dumps(dict(id=serial,method=method,params=params)))
                while True:
                    reply=json.loads(ws.recv())
                    if reply.get('id')==serial:return reply['result']
            def js(code):
                reply=cmd('Runtime.evaluate',dict(expression=code,awaitPromise=True,returnByValue=True));assert 'exceptionDetails' not in reply,reply;return reply['result'].get('value')
            for _ in range(100):
                if js("document.readyState==='complete'&&document.querySelector('#case')?.options.length===90"):break
                time.sleep(.1)
            result=js("""(async()=>{let tested=0,comparisons=0;for(const g of ['all','calibration_instructions','heldout_instructions'])for(const f of ['frozen','adapted'])for(const c of ['positive','median']){el('group').value=g;el('fit').value=f;el('cut').value=c;update();if(el('rates').rows.length!==4)throw Error('table');comparisons++;}el('group').value='all';update();for(let i=0;i<90;i++){el('case').selectedIndex=i;reset();el('tick').value=el('tick').max;draw();const q=Array.from(document.querySelectorAll('canvas')).map(v=>cache.get(v.dataset.source.split('#')[0]));await Promise.all(q.map(im=>im.decode()));if(q.length!==4||q.some(im=>im.naturalWidth<64))throw Error('bad image');tested+=4;}return {cases:90,external_and_wrist_filmstrips:tested,cohort_and_gate_combinations:comparisons};})()""")
            assert result==dict(cases=90,external_and_wrist_filmstrips=360,cohort_and_gate_combinations=12)
            js("el('case').selectedIndex=Math.max(0,d.cases.findIndex(r=>r.retry_goal&&!r.carry_goal));reset();el('tick').value=el('tick').max;draw();el('instruction').scrollIntoView();true")
            time.sleep(.2);shot=cmd('Page.captureScreenshot',dict(format='png',fromSurface=True));(qa/'native_pair.png').write_bytes(base64.b64decode(shot['data']))
            (qa/'browser.json').write_text(json.dumps(result,indent=2)+'\n');ws.close()
        finally:browser.terminate();browser.wait(timeout=12)
if __name__=='__main__':check(Path(sys.argv[1]))
