"""Exercise every locally stored held observation in a disconnected Chromium reader."""
from pathlib import Path
import sys
import tempfile

from coverage_protocol import COVERAGE
from protocol import HERE, save, sha

sys.path.insert(0, str(HERE.parents[1]/"artifacts/overnight_physics"))
from check_bundle import browser


def check():
    target=COVERAGE/"index.html"
    with tempfile.TemporaryDirectory() as folder, browser(Path(folder)/"chrome") as client:
        client.go(target.as_uri())
        state=client.evaluate("""(async()=>{
          const out={};
          for (const name of ['original_disturbed','arrival_test']) {
            el('panel').value=name;init();
            const count=el('case').options.length;if(count!==66)throw Error('Partial case roster');
            let seen=0, images=0;
            for(let i=0;i<count;i++){
              el('case').value=i;draw();
              const photos=[...el('photos').querySelectorAll('img')];
              if(!photos.length)continue;
              seen++;await Promise.all(photos.map(p=>p.decode()));
              if(photos.length!==5)throw Error('Unaligned camera history');
              for(const p of photos){
                if(p.naturalWidth!==128||p.naturalHeight!==64)throw Error('Missing paired physical views');
                const cv=document.createElement('canvas');cv.width=128;cv.height=64;
                const ctx=cv.getContext('2d');ctx.drawImage(p,0,0);
                for(const x of [0,64]){const pixels=ctx.getImageData(x,0,64,64).data;
                  const colors=new Set();for(let j=0;j<pixels.length;j+=16)colors.add(65536*pixels[j]+256*pixels[j+1]+pixels[j+2]);
                  if(colors.size<12)throw Error('Flat camera view');}images++;
              }
            }
            const choices=[];for(const opt of [...el('option').options]){
              el('option').value=opt.value;for(const mode of [...el('mode').options]){
                el('mode').value=mode.value;render();
                if(el('rank').querySelectorAll('tbody tr').length!==4)throw Error('Missing fitted source regime');
                choices.push(opt.value+'/'+mode.value);
              }
            }
            out[name]={count,seen,images,choices};
          }
          return out;
        })()""")
        if client.errors:
            raise RuntimeError(str(client.errors))
        client.screenshot(COVERAGE/"reader.png")
    save(COVERAGE/"browser_verified.json",dict(reader=sha(target),panels=state))


if __name__=="__main__":
    check()
