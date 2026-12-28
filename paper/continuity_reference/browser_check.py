"""Open the archived reader locally and verify real scene selection, scrubbing and rendered camera frames."""
import argparse,json,socket,subprocess,tempfile,time
from pathlib import Path
from urllib.request import urlopen
from websocket import create_connection


def verify(root):
    with tempfile.TemporaryDirectory(prefix="browser-check-",dir=root) as profile:
        dest=Path(profile)/"DevToolsActivePort"
        flags=["/usr/bin/google-chrome","--headless=new","--disable-gpu","--disable-background-networking","--disable-component-update","--no-first-run",
               "--disable-extensions","--no-default-browser-check","--remote-debugging-port=0",f"--user-data-dir={profile}",(root/"index.html").as_uri()]
        proc=subprocess.Popen(flags,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            for _ in range(140):
                if dest.is_file():break
                if proc.poll() is not None:raise RuntimeError(f"Chrome exited {proc.returncode}")
                time.sleep(.1)
            port=dest.read_text().splitlines()[0]
            listing=json.load(urlopen(f"http://127.0.0.1:{port}/json/list",timeout=5))
            ws=create_connection(next(v["webSocketDebuggerUrl"] for v in listing if v["type"]=="page"),timeout=6,suppress_origin=True)
            idx=0
            def val(expr):
                nonlocal idx
                idx+=1
                ws.send(json.dumps(dict(id=idx,method="Runtime.evaluate",params=dict(expression=expr,returnByValue=True,awaitPromise=True))))
                while True:
                    d=json.loads(ws.recv())
                    if d.get("id")==idx:break
                rr=d["result"]
                if "exceptionDetails" in rr:raise ValueError(rr["exceptionDetails"])
                return rr["result"].get("value")
            for _ in range(160):
                if val("document.readyState==='complete' && document.querySelectorAll('#scene option').length>0"):break
                time.sleep(.1)
            result=val("""(async()=>{let scene=document.querySelector('#scene'),tick=document.querySelector('#time'),m=document.querySelector('#p0 select');let n=scene.length,first=scene.value;scene.selectedIndex=n-1;scene.dispatchEvent(new Event('change'));m.value='replay';m.dispatchEvent(new Event('change'));tick.value=tick.max;tick.dispatchEvent(new Event('input'));let imgs=[...document.querySelectorAll('.pane img')];await Promise.all(imgs.map(im=>im.decode()));return {scenes:n,changed:scene.value!==first,control:m.value,images:imgs.map(x=>[x.naturalWidth,x.naturalHeight]),tick:document.querySelector('#tick').textContent,max:+tick.max,last:document.querySelector('#p0 p').textContent}})()""")
            ws.close()
            assert result["changed"] and result["control"]=="replay" and len(result["images"])==4 and all(z[0]>=100 and z[1]>=100 for z in result["images"]) and result["max"]>100
            (root/"browser_check.json").write_text(json.dumps(result,indent=2)+"\n")
            print(result)
        finally:
            if proc.poll() is None:proc.terminate()
            try:proc.wait(timeout=5)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);verify(p.parse_args().root)
