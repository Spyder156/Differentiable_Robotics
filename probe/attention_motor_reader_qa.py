"""Exercise both offline interactive displays in a real locally installed Chromium."""
import argparse,base64,json,shutil,subprocess,tempfile,time,urllib.request
from pathlib import Path
import websocket


def main():
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);parser.add_argument('--mini',action='store_true')
    a=parser.parse_args();r=a.root
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        exe=shutil.which('google-chrome') or shutil.which('chromium')
        proc=subprocess.Popen([exe,'--headless','--no-sandbox','--disable-gpu','--disable-background-networking','--remote-debugging-port=0','--remote-allow-origins=*','--user-data-dir='+td,(r/'index.html').as_uri()],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            port=Path(td)/'DevToolsActivePort'
            for _ in range(90):
                if port.is_file():break
                time.sleep(.1)
            api='http://localhost:'+port.read_text().splitlines()[0]+'/json/list'
            tabs=json.load(urllib.request.urlopen(api))
            ws=websocket.create_connection(next(x['webSocketDebuggerUrl'] for x in tabs if x['type']=='page'),timeout=15)
            rid=0
            def call(method,params):
                nonlocal rid
                rid+=1;ws.send(json.dumps(dict(id=rid,method=method,params=params)))
                while True:
                    v=json.loads(ws.recv())
                    if v.get('id')==rid:return v['result']
            def js(text):
                return call('Runtime.evaluate',dict(expression=text,returnByValue=True)).get('result',{}).get('value')
            call('Emulation.setDeviceMetricsOverride',dict(width=1000,height=1900,deviceScaleFactor=1,mobile=False))
            for _ in range(100):
                if js('document.readyState==="complete"'):break
                time.sleep(.1)
            links=js('[...document.links].map(x=>x.getAttribute("href"))')
            assert all((r/x).is_file() for x in links)
            if a.mini:
                assert js('document.querySelectorAll("canvas").length')==4
                for _ in range(30):
                    if js('[...cache.values()].length>=8&&[...cache.values()].every(i=>i.complete&&i.naturalWidth)'):break
                    time.sleep(.1)
                result=js("(()=>{let was=when.textContent;tick.value=37;tick.oninput();return [was!==when.textContent,document.querySelectorAll('canvas').length,[...cache.values()].every(i=>i.complete&&i.naturalWidth)]})()")
                assert result==[True,4,True],result
            else:
                result=js("(()=>{const a=document.querySelector('polyline').getAttribute('points');axis.value='6';axis.onchange();return [a!==document.querySelector('polyline').getAttribute('points'),document.querySelectorAll('polyline').length,[...document.images].filter(i=>i.naturalWidth===64).length]})()")
                assert result==[True,4,6],result
            png=call('Page.captureScreenshot',dict(format='png'))['data'];(r/'reader_preview.png').write_bytes(base64.b64decode(png))
            (r/'reader_qa.json').write_text(json.dumps(dict(interactive=result,links=links,architecture_figures=js('document.querySelectorAll("figure svg").length')))+'\n')
            ws.close()
        finally:proc.terminate();proc.wait()
if __name__=='__main__':main()
