"""Open the delivered HDD page in Chrome and exercise its model and frame selectors."""
import argparse,base64,hashlib,json,subprocess,tempfile,time,urllib.request
from pathlib import Path
import websocket

def inspect(root):
    with tempfile.TemporaryDirectory(dir=root) as folder:
        proc=subprocess.Popen(['google-chrome','--headless=new','--disable-gpu','--disable-background-networking','--no-first-run','--no-sandbox','--remote-allow-origins=*','--remote-debugging-port=0','--user-data-dir='+folder,'--window-size=1450,1024',(root/'index.html').as_uri()],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            dev=Path(folder)/'DevToolsActivePort'
            for _ in range(120):
                if dev.exists():break
                time.sleep(.1)
            port=dev.read_text().splitlines()[0];tabs=json.load(urllib.request.urlopen('http://localhost:'+port+'/json/list'))
            ws=websocket.create_connection(next(p for p in tabs if p['url'].startswith('file:'))['webSocketDebuggerUrl'],timeout=15,suppress_origin=True);seq=0
            def call(name,params):
                nonlocal seq
                seq+=1;ws.send(json.dumps(dict(id=seq,method=name,params=params)))
                while True:
                    o=json.loads(ws.recv())
                    if o.get('id')==seq:return o['result']
            def js(s):
                z=call('Runtime.evaluate',dict(expression=s,returnByValue=True));assert 'exceptionDetails' not in z,z;return z['result'].get('value')
            for _ in range(100):
                if js('document.readyState==="complete" && document.querySelectorAll("#mc option").length>0'):break
                time.sleep(.1)
            structure=js('({names:[...document.querySelectorAll("#mc option")].map(x=>x.value), photos:[...document.images].map(x=>[x.getAttribute("src"),x.naturalWidth]), subtitle:document.querySelector("#projection-note").textContent,links:[...document.querySelectorAll("a")].map(x=>x.getAttribute("href"))})')
            assert set(structure['names'])==set(['frozen','clean','augment','uniform','selective','uniform3','selective3','signal','signal_optical'])
            assert all(s[1]>0 for s in structure['photos']) and len(structure['photos'])>=3
            assert 'variance' in structure['subtitle']
            for link in structure['links']:assert (root/link).is_file(),link
            before=js('document.querySelector("#orbit").toDataURL()')
            js('document.querySelector("#mc").value="signal_optical";document.querySelector("#mc").onchange();document.querySelector("#fc").value=13;document.querySelector("#fc").oninput();document.querySelector("#orbit").scrollIntoView({block:"center"});true')
            after=js('document.querySelector("#orbit").toDataURL()');assert before!=after
            assert js('document.querySelector("#frame-readout").textContent')=='13'
            shot=call('Page.captureScreenshot',dict(format='png'));(root/'viewer_screenshot.png').write_bytes(base64.b64decode(shot['data']))
            if (root/'native_training/index.html').exists():
                call('Page.navigate',dict(url=(root/'native_training/index.html').as_uri()))
                for _ in range(140):
                    if js('document.readyState==="complete" && document.querySelectorAll("#scene option").length===40'):break
                    time.sleep(.1)
                allrows=js('({starts:document.querySelector("#scene").length, cameras:document.querySelector("#model").length,rows:document.querySelector("#example tbody").rows.length,photos:[...document.images].map(x=>x.naturalWidth),links:[...document.querySelectorAll("a")].map(x=>x.getAttribute("href"))})')
                assert allrows['starts']==40 and allrows['cameras']==5 and allrows['rows']==7 and all(allrows['photos'])
                for link in allrows['links']:assert (root/'native_training'/link).is_file(),link
                one=js('document.querySelector("#example tbody").innerText')
                js('document.querySelector("#scene").value=39;document.querySelector("#model").value="native_shuffled";document.querySelector("#conditioning").value="command";document.querySelector("#coord").value=0;document.querySelector("#horizon").value=0;document.querySelector("#scene").onchange();document.querySelector("#example").scrollIntoView({block:"center"});true')
                assert js('document.querySelector("#example tbody").innerText')!=one
                f=call('Page.captureScreenshot',dict(format='png'));(root/'native_training/browser.png').write_bytes(base64.b64decode(f['data']))
                (root/'native_training/browser_check.json').write_text(json.dumps(allrows,indent=1))
            ws.close()
        finally:proc.terminate();proc.wait(timeout=15)
    (root/'browser_check.json').write_text(json.dumps(dict(structure=structure,page=hashlib.sha256((root/'index.html').read_bytes()).hexdigest(),controls_verified=True,changed_canvas=before!=after),indent=1))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();inspect(a.root)
