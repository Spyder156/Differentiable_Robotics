"""Exercise the offline camera controls in Chromium using only local archive assets."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
import json
import sys
from threading import Thread
from tempfile import TemporaryDirectory
from pathlib import Path
from study import ROOT,record,digest,HERE
sys.path.insert(0,str(HERE.parents[1]/'artifacts/overnight_physics'))
from check_bundle import browser,PIXELS

class Silent(SimpleHTTPRequestHandler):
    def log_message(self,*args):pass

def check(page):
    out=ROOT/'reader';server=ThreadingHTTPServer(('127.0.0.1',0),partial(Silent,directory=str(out)))
    Thread(target=server.serve_forever,daemon=True).start();profile=out/'qa';profile.mkdir(exist_ok=True)
    try:
        with TemporaryDirectory(dir=profile) as d,browser(Path(d)) as c:
            c.go('http://127.0.0.1:'+str(server.server_port)+'/'+page)
            script="""(async()=>{"""+PIXELS+"""
            async function read(){await Promise.all(imgs.map(i=>i.decode()));draw();return [...document.querySelectorAll('.views canvas')].map(photo)}
            let rows=[];let support=cases.length;for(const i of new Set([0,Math.floor(support/2),support-1])){
              el('case').selectedIndex=i;choose();let a=await read();el('time').value=el('time').max;let b=await read();
              if(a.length!==12||b.length!==12||new Set(a).size<2)throw Error('Missing synchronous views');
              el('jump').click();if(+el('time').value!==Math.max(0,active.fork))throw Error('Fork control');
              rows.push({id:active.id,initial:a,terminal:b})
            }
            el('filter').value='changed';reload();return {support,informative:el('case').options.length,examples:rows}})()"""
            checks=c.evaluate(script);assert not c.errors and not c.http_failures
            c.screenshot(profile/(page+'.png'));checks.update(page=digest(out/page),browser_errors=c.errors,missing=c.http_failures)
            record(profile/(page+'.json'),checks)
    finally:server.shutdown();server.server_close()
    print(page,checks['support'],checks['informative'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('page');check(p.parse_args().page)
