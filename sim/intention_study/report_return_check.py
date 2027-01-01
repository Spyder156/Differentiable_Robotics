"""Verify the entire film roster, paired camera pixels, timeline and fit switching offline."""
import sys
from functools import partial
from http.server import ThreadingHTTPServer
from threading import Thread
from contextlib import contextmanager
import tempfile
from pathlib import Path

from report_returns import H, sha
from return_protocol import write

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO/'artifacts/overnight_physics'))
from check_bundle import PIXELS, browser, LocalHandler


@contextmanager
def localhost(root):
    server=ThreadingHTTPServer(('127.0.0.1',0),partial(LocalHandler,directory=str(root)))
    worker=Thread(target=server.serve_forever,daemon=True);worker.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}'
    finally:
        server.shutdown();server.server_close();worker.join()


def check(joint=False):
    base=H/('return_gate' if joint else 'return')
    with tempfile.TemporaryDirectory() as profile, browser(Path(profile)) as chrome, localhost(base) as host:
        chrome.go(host+'/index.html')
        query='''(async()=>{'''+PIXELS+'''
        const seen=new Set();let pairs=0,frames=0,stereo=0;
        function half(c,n){const piece=document.createElement('canvas');piece.width=c.width/2;piece.height=c.height;piece.getContext('2d').drawImage(c,n*piece.width,0,piece.width,c.height,0,0,piece.width,c.height);return photo(piece);}
        const cases=Array.from(cs.options).map(o=>o.value);
        for(const cid of cases){
          cs.value=cid;
          for(const seed of ['11','22','33']){
            ss.value=seed;reload();
            await Promise.all(cards.map(x=>x[3].decode()));
            const starts=[];
            for(const fraction of [0,.53,1]){
              bar.value=Math.round(bar.max*fraction);draw();
              for(let i=0;i<cards.length;i++){
                const [m,c,txt]=cards[i];const l=half(c,0),r=half(c,1);
                if(l===r)throw Error('The two views match on '+cid);
                if(!txt.textContent.includes('goal'))throw Error('Missing terminal label');
                if(fraction===0) starts[i]=l+','+r;
                if(fraction===1 && starts[i]===l+','+r)throw Error('Unchanging physical photos '+cid);
                seen.add(m.image);frames++;stereo+=2;
              }
            }
            pairs++;
          }
        }
        for(const im of document.querySelectorAll('img.figure')){await im.decode();if(im.naturalWidth<100)throw Error('missing figure');}
        return {case_count:cases.length,fit_case_pairs:pairs,distinct_films:seen.size,displayed_stereo_frames:frames,camera_views:stereo};
        })()'''
        result=chrome.evaluate(query)
        assert result['case_count']==(44 if joint else 80)
        assert result['distinct_films']==(660 if joint else 560)
        assert not chrome.errors and not chrome.http_failures,(chrome.errors,chrome.http_failures)
        assert all(v.startswith(host+'/') or not v.startswith(('http:','https:')) for v in chrome.requests)
        chrome.screenshot(base/'figures/browser.png')
    write(base/'browser_verified.json',dict(**result,index_sha256=sha(base/'index.html'),external_requests=0,console_errors=0))


if __name__=='__main__':
    import argparse
    opt=argparse.ArgumentParser();opt.add_argument('--joint',action='store_true')
    check(opt.parse_args().joint)
