"""Exercise the packaged local camera comparison in an actual browser."""
import base64
import json
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import websocket

from actuator_study import HERE
from drive import json_file
from prepare import digest


def run():
    url=(HERE/"viewer.html").as_uri()
    with tempfile.TemporaryDirectory(dir=HERE)as directory:
        profile=Path(directory);proc=subprocess.Popen(["google-chrome","--headless=new","--no-sandbox","--disable-gpu",
              "--disable-background-networking","--remote-allow-origins=*","--remote-debugging-port=0",
              "--window-size=1440,1100","--user-data-dir="+directory,url],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            f=profile/"DevToolsActivePort"
            for _ in range(150):
                if f.exists():break
                time.sleep(.1)
            port=f.read_text().splitlines()[0];tabs=json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list"))
            ws=websocket.create_connection(next(t["webSocketDebuggerUrl"]for t in tabs if t["url"]==url),timeout=15,suppress_origin=True)
            index=0
            def send(name,params):
                nonlocal index
                index+=1;ws.send(json.dumps(dict(id=index,method=name,params=params)))
                while True:
                    result=json.loads(ws.recv())
                    if result.get("id")==index:return result["result"]
            def ev(expression):
                result=send("Runtime.evaluate",dict(expression=expression,returnByValue=True))
                assert "exceptionDetails" not in result,result.get("exceptionDetails")
                return result["result"].get("value")
            def ready():
                for _ in range(130):
                    if ev("document.querySelectorAll('.tile img').length===3 && [...document.querySelectorAll('.tile img')].every(x=>x.complete&&x.naturalWidth===258)"):return
                    time.sleep(.1)
                raise RuntimeError("Three synchronized native images did not load")
            ready();n=ev("cases.length");assert n>=1 and ev("get('summary').rows.length")in (6,7)
            examples=[]
            for i in range(n):
                ev(f"cases.selectedIndex={i};change();slider.value=slider.max;show();true");ready()
                assert ev("get('counter').textContent==slider.max")
                examples.append(ev("study.examples[cases.selectedIndex].id"))
            ev("cases.selectedIndex=0;change();slider.value=Math.min(80,+slider.max);show();true");ready()
            shot=send("Page.captureScreenshot",dict(format="png"));(HERE/"viewer_browser.png").write_bytes(base64.b64decode(shot["data"]))
            ws.close()
        finally:proc.terminate();proc.wait(timeout=15)
    json_file(HERE/"browser_verified.json",dict(viewer_sha256=digest(HERE/"viewer.html"),examples=examples,
               synchronized_images_per_case=3,cameras_per_image=2,scrubber_end_checked=True,screenshot=digest(HERE/"viewer_browser.png")))


if __name__=="__main__":run()
