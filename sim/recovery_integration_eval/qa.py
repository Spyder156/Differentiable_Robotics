"""Validate local and direct-file recovery replays and actual gripper/goal values."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import zipfile
from functools import partial
from http.server import ThreadingHTTPServer
from threading import Thread

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'artifacts/overnight_physics'))
from check_bundle import browser, PIXELS, LocalHandler
from common import save,digest


def historic(c):
    return c.evaluate("""(async()=>{"""+PIXELS+"""
      $('subset').value='all';$('subset').dispatchEvent(new Event('change'));
      if($('trial').options.length!==90)throw Error('Incomplete roster');
      let cells=0,views=0;const ids=new Set;
      for(const opt of $('trial').options){
        $('trial').value=opt.value;$('trial').dispatchEvent(new Event('change'));ids.add(row.id);
        for(const cam of ['rgb','wrist']){
          $('view').value=cam;$('view').dispatchEvent(new Event('change'));
          await Promise.all(cards.map(v=>v.im.decode()));
          for(const k of ['early','late','finish']){
            $(k).click();const expect=k==='finish'?Math.max(...Object.values(row.arms).map(x=>x.steps)):row[k];
            if(+$('time').value!==expect)throw Error('Wrong physical tick');
            for(const item of cards){
              photo(item.cv);cells++;const tt=Math.min(expect,item.a.steps);
              if(!item.note.textContent.includes(labels[item.m.stage[tt]]))throw Error('Wrong named physical stage');
              if(expect>=item.a.steps&&item.stamp.textContent.indexOf('endpoint')<0)throw Error('Missing native terminal state');
            }
          }
          views++;
        }
      }
      let compared=0,fcells=0;
      if(gallery.length!==36)throw Error('Missing common starts');
      for(const r of gallery){
        $('foundationCase').value=r.id;$('foundationCase').dispatchEvent(new Event('change'));
        for(const seed of ['11','22','33']){$('foundationSeed').value=seed;$('foundationSeed').dispatchEvent(new Event('change'));
          await Promise.all(fmovies.map(x=>x.im.decode()));
          for(const tick of [0,Math.floor(+$('ftime').max/2),+$('ftime').max]){$('ftime').value=tick;fdraw();for(const x of fmovies){photo(x.cv);fcells++;}}
          if(!fmovies.every(x=>x.note.textContent.includes('endpoint')))throw Error('Unexpected foundation terminal frame');
          compared++;
        }
      }
      const foundations=[];
      for(const opt of $('foundationPanel').options){$('foundationPanel').value=opt.value;$('foundationPanel').dispatchEvent(new Event('change'));
        if($('foundationTable').querySelectorAll('tr').length<3)throw Error('Missing baseline evidence');foundations.push(opt.value);}
      return {cases:ids.size,real_camera_views:views,physical_stage_canvas_checks:cells,foundation_pairs:compared,foundation_canvas_checks:fcells,foundations};
    })()""")


def check(study,archive=None):
    dst=study/'reader';qa=study/'qa';qa.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=qa) as extracted,TemporaryDirectory(dir='/dev/shm') as prof:
        if archive:
            with zipfile.ZipFile(archive) as z:
                members=z.namelist()
                assert len(members)==len(set(members)) and all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in members) and z.testzip() is None
                z.extractall(extracted)
            dst=Path(extracted)
        http=ThreadingHTTPServer(('127.0.0.1',0),partial(LocalHandler,directory=str(dst)))
        Thread(target=http.serve_forever,daemon=True).start()
        endpoint='http://127.0.0.1:'+str(http.server_port)+'/'
        try:
            with browser(Path(prof)) as c:
                c.go((dst/'index.html').as_uri());assert c.evaluate('window.RECOVERY.cases.length===90')
                c.go(endpoint);result=historic(c)
                assert result['cases']==90 and result['physical_stage_canvas_checks']==1620
                c.evaluate("$('subset').value='late_spoil';choose();$('view').value='wrist';loadTrial();Promise.all(cards.map(x=>x.im.decode())).then(()=>{draw();return true})")
                c.screenshot(qa/'wrist-retained-vs-retry.png')
                assert not c.errors and not c.http_failures,(c.errors,c.http_failures)
                assert not any(u.startswith(('http:','https:')) and not u.startswith(endpoint) for u in c.requests)
        finally:http.shutdown();http.server_close()
    receipt=dict(**result,zip_sha256=digest(archive) if archive else None,direct_file=True,external_requests=0,missing_assets=0,browser_errors=0)
    save(qa/'verified.json',receipt);print(receipt)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('study',type=Path);p.add_argument('--archive',type=Path);a=p.parse_args();check(a.study,a.archive)
