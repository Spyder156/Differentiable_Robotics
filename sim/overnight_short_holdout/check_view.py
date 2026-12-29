"""Verify the actual four visible camera canvases and capture the rendered evidence panel."""
import base64,json,subprocess,sys,tempfile,time,urllib.request
from pathlib import Path
import websocket
from design import write

def verify(page):
    work=page.parent/'browser';work.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        proc=subprocess.Popen(['google-chrome','--headless=new','--no-sandbox','--disable-background-networking','--disable-gpu','--no-first-run','--allow-file-access-from-files','--remote-allow-origins=*','--remote-debugging-port=0','--user-data-dir='+tmp,'--window-size=1400,1080',page.resolve().as_uri()],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            port=Path(tmp)/'DevToolsActivePort'
            for _ in range(100):
                if port.is_file():break
                time.sleep(.1)
            tabs=json.load(urllib.request.urlopen('http://127.0.0.1:'+port.read_text().splitlines()[0]+'/json/list'))
            ws=websocket.create_connection(next(v['webSocketDebuggerUrl'] for v in tabs if v['url']==page.resolve().as_uri()),suppress_origin=True,timeout=8)
            serial=0
            def cdp(method,**params):
                nonlocal serial
                serial+=1;ws.send(json.dumps(dict(id=serial,method=method,params=params)))
                while True:
                    data=json.loads(ws.recv())
                    if data.get('id')==serial:return data['result']
            def js(code):
                result=cdp('Runtime.evaluate',expression=code,returnByValue=True,awaitPromise=True);assert 'exceptionDetails' not in result,result
                return result['result'].get('value')
            finger="Array.from(document.querySelectorAll('#grid canvas'),c=>{let h=0,n=0;const a=c.getContext('2d').getImageData(0,0,c.width,c.height).data;for(let i=0;i<a.length;i+=28){n+=a[i]>45;h=(Math.imul(31,h)+a[i])>>>0}return [n,h]})"
            for _ in range(150):
                if js("document.querySelector('#task')?.options.length===30"):break
                time.sleep(.1)
            sample=[]
            for key,exposure,fit in ((0,'unseen',0),(12,'familiar',-1)):
                assert js("q('task').length")==30
                js(f"q('task').selectedIndex={key};q('seed').selectedIndex={fit}===-1?q('seed').length-1:{fit};q('exposure').value='{exposure}';select();Promise.all(active.map(a=>a.im.decode())).then(()=>render());")
                before=js(finger);assert len(before)==4 and all(v[0]>40 for v in before),before
                js("q('time').value=64;q('time').dispatchEvent(new Event('input'))")
                after=js(finger);assert before!=after and all(v[0]>40 for v in after)
                sample.append(dict(task=key,exposure=exposure,seed=js("q('seed').value"),start=before,tick64=after))
            area=js("(()=>{const a=q('grid').getBoundingClientRect();return {x:a.x+scrollX,y:a.y+scrollY,width:a.width,height:a.height,scale:1}})()")
            png=cdp('Page.captureScreenshot',format='png',clip=area,captureBeyondViewport=True)['data'];(work/'actual_camera_playback.png').write_bytes(base64.b64decode(png))
            write(work/'verified.json',dict(tasks=30,fit_seeds=js("q('seed').length"),exposures=js("q('exposure').length"),checks=sample));ws.close()
        finally:proc.terminate();proc.wait(timeout=10)

if __name__=='__main__':verify(Path(sys.argv[1]))
