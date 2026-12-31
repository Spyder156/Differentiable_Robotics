"""Verify the actual offline pages using disconnected Chromium and real decoded pairs."""
from pathlib import Path
import argparse
import sys
import tempfile
from protocol import OUT,HERE,save,sha

sys.path.insert(0,str(HERE.parents[1]/"artifacts/overnight_physics"))
from check_bundle import browser


def check(root,main=False):
    qa=root/"qa";qa.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=qa) as temp,browser(Path(temp)/"chrome")as c:
        c.go((root/"time_geometry.html").as_uri())
        result=c.evaluate("""(async()=>{const n=get('pick').length;let sample=[];for(const ix of [0,Math.floor(n/2),n-1]){
            get('pick').selectedIndex=ix;render();await get('photo').decode();
            if(get('photo').naturalWidth!==320||get('photo').naturalHeight!==128)throw Error('Missing ten measured frames');
            if(get('plot').querySelectorAll('polyline').length!==3)throw Error('Missing three paths');
            sample.push(rows[ix].id)}return {n,sample}})()""")
        assert result["n"]==132 and not c.errors;c.screenshot(qa/"stationary.png")
        if main:
            c.go((root/"index.html").as_uri())
            new=c.evaluate("""(async()=>{const n=rows.length;let sample=[];for(const ix of [0,Math.floor(n/2),n-1]){
              el('cases').selectedIndex=ix;draw();let images=[...el('futures').querySelectorAll('img')];await Promise.all(images.map(im=>im.decode()));
              if(images.length!==3||images.some(i=>i.naturalWidth!==i.naturalHeight*2))throw Error('Missing true paired cameras');
              for(const img of images){let canvas=document.createElement('canvas');canvas.width=img.naturalWidth;canvas.height=img.naturalHeight;let ctx=canvas.getContext('2d');ctx.drawImage(img,0,0);let p=ctx.getImageData(0,0,canvas.width,canvas.height).data;let colors=new Set;for(let t=0;t<p.length;t+=16)colors.add((p[t]<<16)+(p[t+1]<<8)+p[t+2]);if(colors.size<15)throw Error('Flat camera')}
              sample.push(rows[ix].id)}
              el('different').click();return {n,sample,example:rows[idx].id}})()""")
            assert new["n"]==88 and not c.errors;c.screenshot(qa/"terminal_choices.png")
            result["native"]=new
        save(qa/("final.json"if main else "position.json"),result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=OUT);p.add_argument("--native",action="store_true");a=p.parse_args();check(a.root,a.native)
