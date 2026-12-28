"""Exercise the delivered offline reader and verify linked evidence on the HDD."""
import argparse,base64,hashlib,json,subprocess,tempfile,time,urllib.request
from pathlib import Path
import websocket

def inspect(root):
    with tempfile.TemporaryDirectory(dir=root) as folder:
        cmd=["google-chrome","--headless=new","--disable-gpu","--disable-background-networking","--no-first-run","--no-sandbox","--remote-allow-origins=*","--remote-debugging-port=0","--user-data-dir="+folder,"--window-size=1450,1024",(root/"index.html").as_uri()]
        proc=subprocess.Popen(cmd,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            endpoint=Path(folder)/"DevToolsActivePort"
            for _ in range(70):
                if endpoint.exists():break
                time.sleep(.1)
            port=endpoint.read_text().splitlines()[0];tabs=json.load(urllib.request.urlopen("http://127.0.0.1:"+port+"/json/list"));tab=next(t for t in tabs if t["url"]==(root/"index.html").as_uri())
            ws=websocket.create_connection(tab["webSocketDebuggerUrl"],suppress_origin=True,timeout=10);serial=[0]
            def call(method,params=None):
                serial[0]+=1;wanted=serial[0];ws.send(json.dumps(dict(id=wanted,method=method,params=params or {})))
                while True:
                    m=json.loads(ws.recv())
                    if m.get("id")==wanted:return m["result"]
            def js(s):
                value=call("Runtime.evaluate",dict(expression=s,returnByValue=True,awaitPromise=True))
                assert "exceptionDetails" not in value,value.get("exceptionDetails")
                return value["result"].get("value")
            for _ in range(80):
                if js("document.readyState==='complete' && !!document.querySelector('#model') && document.querySelector('#model').options.length===6"):break
                time.sleep(.12)
            a=js("({title:document.title,head:document.querySelector('h1').innerText,cameras:document.querySelector('#model').options.length,images:document.images.length,missing:[...document.images].filter(i=>!i.complete||!i.naturalWidth).map(i=>i.src),links:[...document.links].map(a=>a.href),tiles:document.querySelector('#featureMap').children.length})")
            assert a["cameras"]==6 and a["tiles"]==16 and not a["missing"],a
            for url in a["links"]:assert Path(urllib.request.url2pathname(urllib.parse.urlparse(url).path)).exists(),url
            before=js("document.querySelector('#trajectory').toDataURL()")
            after=js("(()=>{let s=document.querySelector('#model');s.value='observer';s.dispatchEvent(new Event('input'));let t=document.querySelector('#tick');t.value=21;t.dispatchEvent(new Event('input'));return document.querySelector('#trajectory').toDataURL()})()")
            assert before!=after and js("document.querySelector('#tn').innerText.startsWith('21')")
            motor=js("(()=>{let s=document.querySelector('#servoArm');if(!s.options.length)return 0;s.value='replay';s.dispatchEvent(new Event('input'));return document.querySelector('#servo').children.length})()");assert motor==6
            scr=call("Page.captureScreenshot",{"format":"png"});(root/"reader_preview.png").write_bytes(base64.b64decode(scr["data"]));ws.close()
        finally:proc.terminate();proc.wait(timeout=15)
    out=dict(page=hashlib.sha256((root/"index.html").read_bytes()).hexdigest(),source="Real local Chrome with networking disabled",controls=a,changed_camera_and_frame=True,native_replay_tiles=motor)
    (root/"browser_check.json").write_text(json.dumps(out,indent=1));print(root/"reader_preview.png")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);a=p.parse_args();inspect(a.root)
