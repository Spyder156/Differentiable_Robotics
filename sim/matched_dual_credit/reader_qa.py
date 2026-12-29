"""Exercise the complete native timing reader with actual camera pixels in Chromium."""
import argparse
from functools import partial
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import sys
import tempfile
from threading import Thread
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'artifacts/overnight_physics'))
from check_bundle import browser, LocalHandler
from protocol import write, sha

def check(root):
    reader=root/'reader';data=json.loads((reader/'evidence.json').read_text())
    case_count=len(data['rows']);film_count=len(data['photos'])
    assert case_count>0 and film_count>0
    server=ThreadingHTTPServer(('127.0.0.1',0),partial(LocalHandler,directory=str(reader)))
    thread=Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        with tempfile.TemporaryDirectory(dir=root) as temp,browser(Path(temp)) as c:
            c.go('http://127.0.0.1:'+str(server.server_port)+'/index.html')
            values=c.evaluate("""(async()=>{
                let results=[];let seq=0;
                for(const id of Object.keys(D.photos)){
                    el('case').value=id;choose();
                    for(let i=0;i<100 && (!images.now||!images.wait);i++)await new Promise(r=>setTimeout(r,50));
                    if(!images.now||!images.wait)throw Error('missing paired native camera atlas '+id);
                    for(const t of [0,row.fork,Math.max(...row.steps)]){
                        el('tick').value=t;draw();
                        for(const k of ['now','wait']){
                            let cv=el(k),ctx=cv.getContext('2d'),halves=[];
                            for(const side of [0,112]){
                                let p=ctx.getImageData(side,0,112,112).data,colors=new Set(),signature=0;
                                for(let j=0;j<p.length;j+=56){let x=(p[j]<<16)+(p[j+1]<<8)+p[j+2];colors.add(x);signature=(signature+x*(j+1))%2147483647}
                                if(colors.size<30)throw Error('blank frame '+id);halves.push(signature);seq++;
                            }if(halves[0]===halves[1])throw Error('exterior/wrist duplication');
                        }
                    }results.push(id);
                }
                el('filter').value='all';fill();let count=el('case').options.length;
                let panels=[];for(let o of el('wave').options){el('wave').value=o.value;for(let g of ['all','familiar','withheld_long']){el('exposure').value=g;target();if(!el('target').querySelector('table'))throw Error('missing physical comparison');panels.push(o.value+'/'+g)}}
                return {film_ids:results,camera_checks:seq,source_starts:count,panels:panels.length};
            })()""")
            assert len(values['film_ids'])==film_count and values['source_starts']==case_count
            assert not c.errors and not c.http_failures,(c.errors,c.http_failures)
            c.evaluate("el('filter').value='photos';fill();el('films').scrollIntoView({block:'center'});true")
            c.evaluate("new Promise(resolve=>setTimeout(resolve,400))")
            c.screenshot(reader/'camera-preview.png')
    finally:
        server.shutdown();server.server_close()
    write(reader/'verified.json',dict(html=sha(reader/'index.html'),evidence=sha(reader/'evidence.json'),**values))
    print(values,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);check(p.parse_args().root)
