"""Exercise the standalone four-camera page locally and capture the actual rendered frames."""
import argparse
import base64
import json
from pathlib import Path
import subprocess
import tempfile
import time
import urllib.request
import websocket


def check(page,layout):
    selector,filter_id,grid=("case","dis","pictures") if layout=="stereo" else ("scene","diff","grid")
    root=page.parent
    scratch=root.parent/"browser_validation"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as temp:
        proc=subprocess.Popen(["google-chrome","--headless=new","--disable-gpu","--no-sandbox","--disable-background-networking",
                               "--no-first-run","--allow-file-access-from-files","--remote-allow-origins=*","--remote-debugging-port=0",
                               "--user-data-dir="+temp,"--window-size=1440,980",page.resolve().as_uri()],
                              stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            endpoint=Path(temp)/"DevToolsActivePort"
            for _ in range(100):
                if endpoint.is_file():break
                time.sleep(.1)
            tabs=json.load(urllib.request.urlopen("http://127.0.0.1:"+endpoint.read_text().splitlines()[0]+"/json/list"))
            url=next(t["webSocketDebuggerUrl"]for t in tabs if t["url"]==page.resolve().as_uri())
            ws=websocket.create_connection(url,suppress_origin=True,timeout=8);serial=0
            def call(method,**params):
                nonlocal serial
                serial+=1;ws.send(json.dumps(dict(id=serial,method=method,params=params)))
                while True:
                    out=json.loads(ws.recv())
                    if out.get("id")==serial:return out["result"]
            def js(expr):
                out=call("Runtime.evaluate",expression=expr,returnByValue=True)
                assert "exceptionDetails"not in out,out
                return out["result"].get("value")
            checks=[]
            for select in (0,1):
                for _ in range(100):
                    if js(f"document.getElementById('{selector}')?.length===240"):break
                    time.sleep(.1)
                count=js(f"document.getElementById('{selector}').length");assert count==240,count
                js(f"(()=>{{const c=document.getElementById('{selector}');c.selectedIndex={select};c.dispatchEvent(new Event('change'))}})()")
                def state():
                    return js("Array.from(document.querySelectorAll('canvas'), c=>{const a=c.getContext('2d').getImageData(0,0,c.width,c.height).data;let bright=0,hash=0;for(let i=0;i<a.length;i+=28){bright+=a[i]>45;hash=(Math.imul(hash,31)+a[i])>>>0}return [bright,hash]})")
                for _ in range(100):
                    before=state()
                    if len(before)==4 and all(a[0]>20 for a in before):break
                    time.sleep(.1)
                assert len(before)==4 and all(a[0]>20 for a in before),before
                js("document.getElementById('time').value=64; document.getElementById('time').dispatchEvent(new Event('input'))")
                after=state();assert before!=after and all(a[0]>20 for a in after)
                checks.append(dict(case=select,at_start=before,at_tick64=after))
            js(f"document.getElementById('{filter_id}').click()")
            disagreements=js(f"document.getElementById('{selector}').length")
            assert 0<disagreements<240,disagreements
            js(f"document.getElementById('{filter_id}').click()")
            time.sleep(.15)
            js("document.getElementById('time').value=64; document.getElementById('time').dispatchEvent(new Event('input'))")
            area=js(f"(()=>{{const b=document.getElementById('{grid}').getBoundingClientRect();return {{x:b.x+scrollX,y:b.y+scrollY,width:b.width,height:b.height,scale:1}}}})()")
            png=call("Page.captureScreenshot",format="png",clip=area,captureBeyondViewport=True)["data"]
            (root/"actual_camera_playback.png").write_bytes(base64.b64decode(png))
            (root/"browser_check.json").write_text(json.dumps(dict(choices=240,outcome_disagreement_choices=disagreements,checks=checks),indent=2)+"\n")
            ws.close()
        finally:
            proc.terminate();proc.wait(timeout=10)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("page",type=Path);p.add_argument("layout",choices=("stereo","precision"));args=p.parse_args();check(args.page,args.layout)
