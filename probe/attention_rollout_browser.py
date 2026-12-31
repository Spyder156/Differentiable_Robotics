"""Exercise the two-view synchronized native replay in a disconnected browser."""
from pathlib import Path
import sys
import tempfile
from attention_rollout_protocol import NATIVE
from attention_rollout_publication import put

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'artifacts/overnight_physics'))
from check_bundle import browser


def check(page):
    file=NATIVE/'reader'/page
    qa=NATIVE/'reader/qa';qa.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=qa) as temporary,browser(Path(temporary)/'chrome') as c:
        c.go(file.as_uri())
        result=c.evaluate("""(async()=>{
          let out=[];
          for(let g=0;g<$('group').options.length;g++){
            $('group').selectedIndex=g;setGroup();
            const num=$('case').options.length;
            for(const i of [...new Set([0,Math.floor(num/2),num-1])]){
              $('case').selectedIndex=i;setCase();await Promise.all([imgs.left.decode(),imgs.right.decode()]);
              for(const key of ['left','right']){
                const row=arms[key],im=imgs[key];if(im.naturalWidth!==128||im.naturalHeight!==64*row.shots.length)throw Error('Missing native video');
              }
              $('tick').value=Math.floor(Number($('tick').max)/2);paint();
              out.push({group:$('group').value,id:$('case').value,methods:[arms.left.arm,arms.right.arm],tick:$('clock').textContent})
            }
          }
          $('group').selectedIndex=0;setGroup();$('case').selectedIndex=0;setCase();await Promise.all([imgs.left.decode(),imgs.right.decode()]);paint();
          return {groups:$('group').options.length,checked:out}
        })()""")
        if c.errors:raise RuntimeError(c.errors)
        c.screenshot(qa/(file.stem+'.png'))
    put(qa/(file.stem+'.json'),result)
    return result


if __name__=='__main__':print(check(sys.argv[1] if len(sys.argv)>1 else 'index.html'))
