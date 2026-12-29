"""Exercise the offline acquisition reader across every real window, gallery and match type."""
import base64
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import urllib.request
import websocket

def verify(reader):
    qa=reader/'qa';qa.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='acquisition-reader-',dir='/dev/shm') as profile:
        process=subprocess.Popen(['google-chrome-stable','--headless=new','--disable-gpu','--no-first-run','--disable-background-networking','--remote-debugging-address=127.0.0.1','--remote-debugging-port=0','--window-size=1440,1100','--user-data-dir='+profile,(reader/'index.html').as_uri()],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            port_file=Path(profile)/'DevToolsActivePort'
            for _ in range(120):
                if port_file.is_file():break
                time.sleep(.1)
            port=int(port_file.read_text().splitlines()[0]);tabs=json.load(urllib.request.urlopen('http://localhost:'+str(port)+'/json/list'))
            web=websocket.create_connection(next(v['webSocketDebuggerUrl'] for v in tabs if v['type']=='page'),timeout=70,suppress_origin=True)
            serial=0
            def send(method,params):
                nonlocal serial
                serial+=1;web.send(json.dumps(dict(id=serial,method=method,params=params)))
                while True:
                    reply=json.loads(web.recv())
                    if reply.get('id')==serial:
                        assert 'error' not in reply,reply
                        return reply['result']
            def evaluate(js):
                result=send('Runtime.evaluate',dict(expression=js,awaitPromise=True,returnByValue=True))
                assert 'exceptionDetails' not in result,result
                return result['result'].get('value')
            for _ in range(200):
                if evaluate("document.readyState==='complete' && document.querySelector('#case')?.options.length===142"):break
                time.sleep(.1)
            result=evaluate("""(async()=>{
             let result={};let total=0;
             for(const a of ['causal','bidi'])for(const f of ['held_out_instruction','held_out_instruction_and_object'])for(const s of ['registered','same_query_tick']){
               el('actor').value=a;el('fold').value=f;el('sample').value=s;aggregate();
               const count=el('case').options.length;let rendered=0;
               for(let i=0;i<count;i++){
                 el('case').selectedIndex=i;example();
                 const canvases=Array.from(document.querySelectorAll('#neg canvas,#pos canvas'));
                 if(canvases.length!==6 || el('scores').rows.length!==7 || el('aggregate').rows.length!==7)throw Error('missing fields');
                 const images=canvases.map(c=>imageCache.get(c.dataset.source));await Promise.all(images.map(im=>im.decode()));
                 if(images.some(im=>im.naturalWidth!==384)||!el('source').textContent.includes('is excluded'))throw Error('missing image or source');
                 rendered+=6;
               }
               result[[a,f,s].join('/')]=[count,rendered];total+=rendered;
             }
             return {combinations:result,rendered_cells:total,images:imageCache.size};
            })()""")
            assert result['rendered_cells']==(279+53)*6*2 and result['images']==332,result
            for scope in ['registered','same_query_tick']:
                evaluate("el('actor').value='bidi';el('fold').value='held_out_instruction';el('sample').value='"+scope+"';aggregate();document.querySelector('#instruction').scrollIntoView({block:'start'});true")
                time.sleep(.17)
                png=send('Page.captureScreenshot',dict(format='png',fromSurface=True));(qa/(scope+'.png')).write_bytes(base64.b64decode(png['data']))
            web.close()
            (qa/'browser.json').write_text(json.dumps(result,indent=2)+'\n');print(result,flush=True)
        finally:
            process.terminate();process.wait(timeout=12)
if __name__=='__main__':verify(Path(sys.argv[1]))
