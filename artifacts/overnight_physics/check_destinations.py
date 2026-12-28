"""Verify both goal films in the local reader and capture the actual synchronized view."""
import base64
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen

import websocket


def check(root):
    reader = root/"reader"
    with tempfile.TemporaryDirectory(dir=root,ignore_cleanup_errors=True) as profile:
        chrome=subprocess.Popen(["google-chrome","--headless=new","--no-sandbox","--disable-dev-shm-usage",
            "--disable-background-networking","--disable-gpu","--window-size=1440,1200","--remote-debugging-port=0",
            "--user-data-dir="+profile,"about:blank"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            address=Path(profile)/"DevToolsActivePort"
            for _ in range(90):
                if address.is_file():break
                time.sleep(.1)
            port=address.read_text().splitlines()[0]
            pages=json.load(urlopen(f"http://127.0.0.1:{port}/json/list"))
            ws=websocket.create_connection(next(p["webSocketDebuggerUrl"] for p in pages if p["type"]=="page"),suppress_origin=True,timeout=20)
            counter=0
            def call(method,**params):
                nonlocal counter
                counter+=1
                ws.send(json.dumps(dict(id=counter,method=method,params=params)))
                while True:
                    msg=json.loads(ws.recv())
                    if msg.get("id")==counter:
                        assert "error" not in msg,msg
                        return msg["result"]
            def js(expr):
                response=call("Runtime.evaluate",expression=expr,returnByValue=True)
                assert "exceptionDetails" not in response,response
                return response["result"].get("value")
            call("Page.navigate",url="http://127.0.0.1:8851/reader/")
            for _ in range(100):
                if js("document.querySelectorAll('#clip option').length")>=2:break
                time.sleep(.1)
            cases=[]
            for pair in ("bowl","bottle"):
                js(f"""(()=>{{let s=document.querySelector('#clip');s.value=[...s.options].find(o=>o.textContent==='Same world, two destinations · {pair}').value;s.dispatchEvent(new Event('change'));let t=document.querySelector('#tick');t.value=60;t.dispatchEvent(new Event('input'));}})()""")
                for _ in range(80):
                    visible=js("""[...document.querySelectorAll('#views .cameras canvas')].every(c=>c.width===128&&c.getContext('2d').getImageData(0,0,128,128).data.some((v,i)=>i%4===0&&v>50))""")
                    if visible:break
                    time.sleep(.1)
                state=js("""({goal:document.querySelector('#goal').textContent,tick:document.querySelector('#tickOut').textContent,views:document.querySelectorAll('#views article').length,cameras:document.querySelectorAll('#views .cameras canvas').length,metrics:[...document.querySelectorAll('#views .figcap')].map(x=>x.textContent)})""")
                assert visible and state["views"]==2 and state["cameras"]==4 and state["tick"]=="60 ticks"
                assert all("replan p (requested / other goal)" in row for row in state["metrics"])
                cases.append(state)
                if pair=="bowl":
                    clip=js("""(()=>{let b=document.querySelector('#films').getBoundingClientRect();return {x:b.x+window.scrollX,y:b.y+window.scrollY,width:b.width,height:b.height,scale:1}})()""")
                    png=call("Page.captureScreenshot",format="png",clip=clip,captureBeyondViewport=True)["data"]
                    (reader/"matched-destinations.png").write_bytes(base64.b64decode(png))
            (reader/"destination_playback.json").write_text(json.dumps(cases,indent=2)+"\n")
            ws.close()
        finally:
            chrome.terminate()
            chrome.wait(timeout=15)


if __name__=="__main__":
    check(Path(sys.argv[1]))

