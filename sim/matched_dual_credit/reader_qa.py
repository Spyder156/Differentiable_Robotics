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

def check(root, deployment_only=False):
    reader=root/'reader';data=json.loads((reader/'evidence.json').read_text())
    case_count=len(data['rows']);film_count=len(data['photos'])
    assert case_count>0 and (deployment_only or film_count>0)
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
            values['deployed_camera_checks']=c.evaluate("""(async()=>{
                const cases=D.deployment.rows;let checked=0;
                for(const [id,r] of Object.entries(cases)){el('liveCase').value=id;el('liveCase').dispatchEvent(new Event('change'));
                    for(const t of [0,40,Math.max(...Object.values(r.arms).map(x=>x.steps))]){
                        el('liveTick').value=t;el('liveTick').dispatchEvent(new Event('input'));
                        for(const [k,a] of Object.entries(r.arms)){
                            let cv=el('deploy_'+k),ctx=cv.getContext('2d');
                            for(let retry=0;retry<60;retry++){
                                let p=ctx.getImageData(0,0,cv.width,cv.height).data,nonzero=0;
                                for(let j=0;j<p.length;j+=12)nonzero+=p[j]>5;
                                if(nonzero>50)break;await new Promise(x=>setTimeout(x,50));
                            }
                            let h=cv.height,w=cv.width/2,hashes=[];for(let offset of [0,w]){
                                let p=ctx.getImageData(offset,0,w,h).data,colors=new Set(),sum=0;
                                for(let j=0;j<p.length;j+=12){let v=(p[j]<<16)+(p[j+1]<<8)+p[j+2];colors.add(v);sum=(sum+v*(j+1))%2147483647}
                                if(colors.size<25)throw Error('No real camera '+id+'/'+k);hashes.push(sum);checked++;
                            }
                            if(hashes[0]===hashes[1])throw Error('Identical dual camera '+k);
                            let plans=a.launch.filter(x=>x<=t).length,info=el('deployInfo_'+k).textContent;
                            if(!info.includes(plans+' plans'))throw Error('Wrong query count '+info);
                        }
                    }
                }return checked;
            })()""")
            assert values['deployed_camera_checks']==8*3*3*2
            values['transfer_camera_checks']=c.evaluate("""(async()=>{
                if(!D.transferRows.length)return 0;el('filter').value='transfer';fill();let checks=0;
                for(const example of D.transferRows){
                    el('case').value=example.id;choose();
                    for(let i=0;i<100&&(!images.now||!images.wait);i++)await new Promise(x=>setTimeout(x,25));
                    if(!images.now||!images.wait)throw Error('Missing actual held-out paired camera '+example.id);
                    for(let t of [Math.max(0,example.fork),Math.max(...example.steps)]){
                        el('tick').value=t;draw();for(let k of ['now','wait']){
                            const ctx=el(k).getContext('2d');let signs=[];
                            for(let x of [0,112]){let p=ctx.getImageData(x,0,112,112).data,colors=new Set(),signature=0;
                                for(let j=0;j<p.length;j+=64){let v=(p[j]<<16)+(p[j+1]<<8)+p[j+2];colors.add(v);signature=(signature+v*j)%2147483647}
                                if(colors.size<25)throw Error('Blank transfer film '+example.id);signs.push(signature);checks++;
                            }
                            if(signs[0]===signs[1])throw Error('Duplicate transfer cameras');
                        }
                    }
                }return checks;
            })()""")
            assert values['transfer_camera_checks']==8*len(data.get('transferRows',[]))
            assert not c.errors and not c.http_failures,(c.errors,c.http_failures)
            c.evaluate("el('livePanel').scrollIntoView({block:'center'});true" if deployment_only else "el('filter').value='photos';fill();el('films').scrollIntoView({block:'center'});true")
            c.evaluate("new Promise(resolve=>setTimeout(resolve,400))")
            c.screenshot(reader/('deployment-preview.png' if deployment_only else 'camera-preview.png'))
    finally:
        server.shutdown();server.server_close()
    write(reader/('deployment_verified.json' if deployment_only else 'verified.json'),dict(html=sha(reader/'index.html'),evidence=sha(reader/'evidence.json'),**values))
    print(values,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--deployment-only',action='store_true');a=p.parse_args();check(a.root,a.deployment_only)
