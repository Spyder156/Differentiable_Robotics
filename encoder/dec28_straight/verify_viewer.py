"""Exercise the offline viewer in Chromium and preserve one evidence screenshot."""
import argparse,base64,json,subprocess,tempfile,time,urllib.request
from pathlib import Path
import websocket


def run(folder):
    page=(folder/'index.html').resolve()
    with tempfile.TemporaryDirectory(dir=folder) as profile:
        proc=subprocess.Popen(['google-chrome','--headless=new','--no-sandbox','--disable-gpu','--disable-background-networking','--no-first-run','--remote-allow-origins=*','--remote-debugging-port=0','--window-size=1400,1100','--user-data-dir='+profile,page.as_uri()],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            portfile=Path(profile)/'DevToolsActivePort'
            for _ in range(100):
                if portfile.exists():break
                time.sleep(.1)
            port=int(portfile.read_text().splitlines()[0]);targets=json.load(urllib.request.urlopen(f'http://localhost:{port}/json/list'))
            tab=next(t for t in targets if t['type']=='page' and t['url'].startswith('file:'))
            ws=websocket.create_connection(tab['webSocketDebuggerUrl'],timeout=10,suppress_origin=True)
            def call(method,params,id):
                ws.send(json.dumps(dict(id=id,method=method,params=params)))
                while True:
                    msg=json.loads(ws.recv())
                    if msg.get('id')==id:return msg['result']
            def evaluate(expression,i):return call('Runtime.evaluate',dict(expression=expression,returnByValue=True),i)['result']['value']
            for i in range(100):
                if evaluate("document.readyState==='complete' && document.querySelector('#rgb')?.naturalWidth===224",i):break
                time.sleep(.1)
            result=evaluate("""(()=>{const q=s=>document.querySelector(s);q('#method').value='INERTIA v1c';q('#method').dispatchEvent(new Event('input'));q('#time').value=33;q('#time').dispatchEvent(new Event('input'));q('#goal').value=2;q('#goal').dispatchEvent(new Event('change'));return {frame:q('#tick').textContent,scene:q('#scene').value,choice:q('#physicalstat').textContent,geometry:q('#geom').textContent,representationCount:q('#method').options.length,physicalScenes:q('#scene').options.length,rows:q('#readouts table').rows.length}})()""",201)
            assert 'Frame 66' in result['frame'] and 'translate arm' in result['choice'] and result['representationCount']>=7 and result['physicalScenes']==4 and result['rows']>=5
            evaluate("document.querySelector('#episode').scrollIntoView(); true",202);time.sleep(.2)
            if evaluate("!document.querySelector('#subpixelsec').hidden",208):
                text=evaluate("(()=>{const m=document.querySelector('#subname'),q=document.querySelector('#subshift');m.value='INERTIA native';q.value=-6;q.dispatchEvent(new Event('input'));return document.querySelector('#subvalue').textContent})()",209)
                assert text=='-6 pixels'
            if evaluate("!document.querySelector('#trueprecision').hidden",210):
                text=evaluate("(()=>{const w=document.querySelector('#prworld'),g=document.querySelector('#prgoal');w.value='nativebf__native32';g.value=4;g.dispatchEvent(new Event('input'));return document.querySelector('#prdesc').textContent})()",211)
                assert 'requested +y' in text and 'hand error' in text
            if evaluate("!document.querySelector('#offgridsec').hidden",212):
                off=evaluate("(()=>{const g=document.querySelector('#offgoal');g.value=15;g.dispatchEvent(new Event('input'));return document.querySelector('#offdesc').textContent})()",213)
                assert '337.5°' in off and 'hand error' in off
            reference=evaluate("document.querySelector('#simple').textContent",205)
            assert '16 nearest' in reference and '31.4%' in reference
            if evaluate("!document.querySelector('#motorsection').hidden",206):
                tick=evaluate("(()=>{const q=document.querySelector('#motortime');q.value=52;q.dispatchEvent(new Event('input'));return document.querySelector('#fixeddesc').textContent})()",207)
                assert 'plans so far' in tick
            time.sleep(.25)
            images=evaluate("[...document.querySelectorAll('img')].filter(i=>i.src).map(i=>[i.id,i.naturalWidth])",203)
            assert all(n==(128 if key in ('fixedframe','adaptiveframe') else 224) for key,n in images),images
            shot=call('Page.captureScreenshot',dict(format='png'),204);(folder/'viewer-evidence.png').write_bytes(base64.b64decode(shot['data']))
            result['image_widths']=images;(folder/'viewer-qa.json').write_text(json.dumps(result,indent=2));print(result);ws.close()
        finally:proc.terminate();proc.wait(timeout=15)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);a=p.parse_args();run(a.folder)

