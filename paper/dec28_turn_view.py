"""Render two independent native trajectories in a shared, source-calibrated frame."""
import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image


def jpeg(array):
    buf=io.BytesIO();Image.fromarray(array).save(buf,'JPEG',quality=91)
    return 'data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode()


def unit(v):
    return v/max(np.linalg.norm(v),1e-12)


def build(root):
    target=root/'turn_transfer'
    panels={}
    for k in ['inertia32','dino32']:
        scenes=[]
        with np.load(target/(k+'_source.npz')) as f:
            z=f['steps'];keys=f['key'];groups=f['task']
            means=np.stack([z[groups==g,:,1:].sum(2).mean(0) for g in np.unique(groups)]).mean(0)
            x=unit(means[0]-means[1]);v=means[2]-means[3];y=unit(v-(v@x)*x)
            source_key=str(keys[0]);source=z[0]
        with np.load(target/(k+'_test.npz')) as f:
            j=np.where(np.char.startswith(f['task'],'10:'))[0][0]
            test_key=str(f['key'][j]);test=f['steps'][j]
        for key,z,folder,fresh in [(source_key,source,root/'counterfactual/scenes',False),(test_key,test,root/'precision_physical/scenes',True)]:
            with np.load(folder/(key+'.npz')) as f:
                obs=f['history'][-1];episodes=f['rgb'][2:6][:,[3,7] if fresh else [0,1]]
            pts=np.stack([np.zeros_like(z[:,1]),z[:,1],z[:,1]+z[:,2]],axis=1)
            projection=pts@np.stack([x,y],axis=1)
            tang=z[:,1:];d=tang[:,0];e=tang[:,1]
            cosine=np.sum(d*e,-1)/(np.linalg.norm(d,axis=-1)*np.linalg.norm(e,axis=-1)).clip(1e-12)
            scenes.append(dict(key=key,coords=projection.tolist(),bend=np.rad2deg(np.arccos(cosine.clip(-1,1))).tolist(),
                               photos=[[jpeg(obs),jpeg(fr[0]),jpeg(fr[1])] for fr in episodes]))
        lim=max(abs(v) for scene in scenes for cmd in scene['coords'] for xy in cmd for v in xy)
        panels[k]=dict(scenes=scenes,limit=lim*1.08)
    data=json.dumps(panels,separators=(',',':'))
    document="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Can a visual turn transfer?</title>
<style>*{box-sizing:border-box}body{max-width:1000px;margin:auto;padding:3vw;font:16px/1.5 system-ui;color:#21383b;background:#fbfcf9}h1{font:42px/1.05 Georgia;margin:.5em 0}label{display:inline-block;margin:0 1em 1em 0}select{padding:.45em;font:inherit}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:18px}article{padding:14px;border:1px solid #cad7d0;border-radius:6px;background:white}.frames{display:flex}.frames figure{margin:0;width:33.33%}img{width:100%;display:block}figcaption{font-size:12px}svg{display:block;width:100%;height:220px;margin:.6em 0}h2{font-size:19px}p{max-width:85ch}small{color:#526663}a{color:#135b68}</style>
<h1>Does the same command leave a recognizable turn?</h1><p>Choose a physical command. Two different LIBERO scenes execute it for eight ticks. The three dots show the starting image, the fourth tick and the eighth tick in the same pair of source-calibrated visual axes. The reported bend uses all 544 coordinates.</p>
<label>Camera <select id="encoder"><option value="inertia32">INERTIA · FP32</option><option value="dino32">DINO · FP32</option></select></label>
<label>Command <select id="cmd"><option>Move +x</option><option>Move −x</option><option>Move +y</option><option>Move −y</option></select></label><main></main>
<p>The axes come from camera displacements on 240 source states. Every path begins at its own starting image, translated to the origin. Both scenes share one scale within each camera. These two-dimensional views omit most coordinates. Our cross-task measurement compares the full signed planes of the incoming and outgoing changes. The examples are the first source and excluded task in the registered manifests.</p><p><a href="summary.json">Cardinal-action measurements</a> · <a href="protocol.json">Measurement protocol</a></p>
<script>const P=DATA;function update(){const model=P[encoder.value],j=cmd.selectedIndex,main=document.querySelector('main');main.innerHTML='';
model.scenes.forEach((s,i)=>{const a=document.createElement('article'),coords=s.coords[j].map(([x,y])=>[150+105*x/model.limit,115-105*y/model.limit]);const mark=coords.map(([x,y],n)=>'<circle cx="'+x+'" cy="'+y+'" r="'+(n===2?5:4)+'" fill="'+['#526663','#cc8b33','#03685f'][n]+'"/>').join('');
a.innerHTML='<h2>'+['Source calibration example','Different instruction · held out'][i]+'</h2><small>'+s.key+'</small><div class="frames">'+s.photos[j].map((p,n)=>'<figure><img src="'+p+'" alt="Native external-camera observation at tick '+[0,4,8][n]+'"><figcaption>Tick '+[0,4,8][n]+'</figcaption></figure>').join('')+'</div><svg viewBox="0 0 300 230" role="img" aria-label="Three physical times projected into the shared source action axes"><path d="M20 115h260 M150 5v215" stroke="#b8c8c0"/><text x="275" y="108" font-size="10">x</text><text x="155" y="15" font-size="10">y</text><polyline fill="none" stroke="#39736e" stroke-width="2.5" points="'+coords.map(q=>q.join(',')).join(' ')+'"/>'+mark+'</svg><b>Measured bend '+s.bend[j].toFixed(1)+'°</b>';main.append(a);});}encoder.onchange=cmd.onchange=update;update();</script></html>""".replace('const P=DATA;','const P='+data+';')
    dest=target/'index.html';tmp=dest.with_suffix('.part');tmp.write_text(document);tmp.replace(dest)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);build(parser.parse_args().root)
