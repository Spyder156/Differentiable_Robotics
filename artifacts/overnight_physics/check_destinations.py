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
            microscope=reader/"solver-microscope.html"
            if microscope.is_file():
                call("Page.navigate",url=microscope.resolve().as_uri())
                for _ in range(100):
                    if js("document.body?.dataset.ready==='true'"):break
                    time.sleep(.1)
                assert js("document.body?.dataset.ready==='true'")
                selections=js("""(()=>{const out=[];for(const arm of ['dino','ordered','static'])for(const p of ['bf16','fp16'])for(const lag of [1,8,25]){if(arm==='dino'&&p==='fp16')continue;el('arm').value=arm;el('prec').value=p;el('lag').value=lag;el('tick').value=50;render();out.push({arm,p,lag,width:el('width').textContent,hand:el('hand').textContent,angle:el('low').textContent,image:el('right').getContext('2d').getImageData(0,0,224,224).data.some((x,i)=>i%4===0&&x>60),difference:el('diff').getContext('2d').getImageData(0,0,224,224).data.some((x,i)=>i%4===0&&x>0)})}el('arm').value='ordered';el('prec').value='bf16';el('lag').value=25;render();return out})()""")
                assert len(selections)==15 and all(s["image"] and s["difference"] and "°" in s["angle"] for s in selections)
                (reader/"solver_playback.json").write_text(json.dumps(selections,indent=2))
                png=call("Page.captureScreenshot",format="png",captureBeyondViewport=True)["data"]
                (reader/"solver-playback.png").write_bytes(base64.b64decode(png))
            two=reader/"two-camera-calibration.html"
            if two.is_file():
                call("Page.navigate",url=two.resolve().as_uri())
                for _ in range(120):
                    if js("document.body?.dataset.ready==='true' && typeof records!=='undefined'"):break
                    time.sleep(.1)
                assert js("document.body?.dataset.ready==='true' && typeof records!=='undefined'")
                response=call("Runtime.evaluate",expression="""(async()=>{
                  const results=[];
                  for(const scene of Object.keys(records)){
                    el('scene').value=scene;
                    for(const radius of [0,1])for(const pos of [0,25]){
                      el('radius').value=radius;el('axis').value=pos;el('encoder').value=pos?'dino':'ordered';
                      await draw();
                      const maximum=id=>{const d=el(id).getContext('2d').getImageData(0,0,224,224).data;let m=0;for(let i=0;i<d.length;i+=4)m=Math.max(m,d[i]);return m};
                      results.push({scene,radius,pos,reference:records[scene].states[1+26*radius+pos],exterior:maximum('front'),wrist:maximum('wrist'),change:maximum('frontDelta'),coordinate:el('coordinates').textContent,metrics:el('rows').rows.length});
                    }
                  }
                  return results
                })()""",awaitPromise=True,returnByValue=True)
                assert "exceptionDetails" not in response,response
                checks=response["result"]["value"]
                assert len(checks)==32 and all(v["exterior"]>0 and v["wrist"]>0 and v["metrics"]==4 and "mm" in v["coordinate"] for v in checks)
                (reader/"two_camera_playback.json").write_text(json.dumps(checks,indent=2))
            long_replay=reader/"long-instructions.html"
            if long_replay.is_file():
                call("Page.navigate",url=long_replay.resolve().as_uri())
                for _ in range(150):
                    if js("document.body?.dataset.ready==='true' && typeof samples!=='undefined'"):break
                    time.sleep(.1)
                response=call("Runtime.evaluate",expression="""(async()=>{
                  let output=[];
                  for(const scene of Object.keys(samples)){
                    for(const [j,method] of Object.keys(names).entries()){
                      el('scene').value=scene;el('arm0').value=method;el('time').value=j*10;
                      await draw();let frame=el('rgb0').getContext('2d').getImageData(0,0,128,128).data;
                      output.push({scene,method,photo:frame.some((v,k)=>k%4===0&&v>65),measurement:el('stats0').textContent,outcome:el('end0').textContent});
                    }
                  }
                  return output
                })()""",awaitPromise=True,returnByValue=True)
                assert "exceptionDetails" not in response,response
                checks=response["result"]["value"]
                assert len(checks)==60 and all(v["photo"] and "jaw" in v["measurement"] for v in checks)
                (reader/"long_playback.json").write_text(json.dumps(checks,indent=2))
            from recovery_playback import check as check_recovery
            check_recovery(root,call,js)
            from maturity_playback import check as check_maturity
            check_maturity(root,call,js)
            ws.close()
        finally:
            chrome.terminate()
            chrome.wait(timeout=15)


if __name__=="__main__":
    check(Path(sys.argv[1]))

