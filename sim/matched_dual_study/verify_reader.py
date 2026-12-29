"""Exercise all published camera slots and run navigation in a local Chromium session."""
import argparse
from functools import partial
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import sys
import tempfile
from threading import Thread

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"artifacts/overnight_physics"))
from check_bundle import browser, LocalHandler


def check(root,reader):
    server=ThreadingHTTPServer(("127.0.0.1",0),partial(LocalHandler,directory=str(reader)))
    thread=Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        with tempfile.TemporaryDirectory(dir=root) as temp,browser(Path(temp)) as tab:
            url=f"http://127.0.0.1:{server.server_port}/"
            tab.go(url)
            result=tab.evaluate("""(async()=>{
              let cells=0;
              for(let i=0;i<D.visual.length;i++){
                sel.value=String(i);load();
                await Promise.all(images.map(img=>img.decode()));
                for(const t of [0,Math.floor(+slider.max/2),+slider.max]){
                  slider.value=t;draw();
                  for(const c of cards){
                    const ctx=c.canvas.getContext("2d");
                    for(const x of [0,64]){
                      const pix=ctx.getImageData(x,0,64,64).data;
                      let min=255,max=0;for(let j=0;j<pix.length;j+=4){min=Math.min(min,pix[j]);max=Math.max(max,pix[j]);}
                      if(max-min<1) throw Error("uniform camera on "+data.id+" at "+t);
                      cells++;
                    }
                  }
                }
              }
              sel.value="0";load();await Promise.all(images.map(im=>im.decode()));
              play.click();await new Promise(r=>setTimeout(r,180));pause();if(+slider.value<2)throw Error("playback stalled");
              return {cases:D.visual.length,camera_checks:cells,table_rows:document.querySelectorAll("tr").length,
                      complete_scratch_arms:D.scratch.length};
            })()""")
            assert result["camera_checks"]==result["cases"]*24
            for relative in ("architecture.png","architecture.pdf","rollouts/matched.rrd"):
                from urllib.request import urlopen
                with urlopen(url+relative) as payload:
                    length=int(payload.headers["Content-Length"])
                    assert payload.status==200 and length>1000 and len(payload.read())==length
            tab.go(url+"displacement.html")
            tab.go(url+"credit/index.html")
            tab.go(url+"scratch/index.html")
            tab.go(url+"demonstration.html")
            assert not tab.errors and not tab.http_failures,(tab.errors,tab.http_failures)
    finally:server.shutdown();server.server_close()
    (root/"reader_verified.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--reader",type=Path)
    a=p.parse_args();print(check(a.root,a.reader or a.root/"reader"))
