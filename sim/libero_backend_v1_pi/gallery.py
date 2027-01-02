"""Render the preselected native-resolution stereo comparison from verified physical trials."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image


ARMS=("native","native_return","geometry_return")
LABELS=("Ordinary π0.5","Ordinary π0.5 with terminal returns","Temporal mixer with terminal returns")


def render(root):
    scenes=[]
    baseline_only=(root/"baseline_only.json").is_file()
    selected=zip(ARMS[:1],LABELS[:1]) if baseline_only else zip(ARMS,LABELS)
    for arm,title in selected:
        path=root/"native/gallery"/arm/"spatial_t00_i17.npz"
        entry=root/"native/trials"/arm/"step002048/spatial_t00_i17.json"
        receipt=json.loads(entry.read_text())
        assert hashlib.sha256(path.read_bytes()).hexdigest()==receipt["gallery_sha256"]
        with np.load(path,allow_pickle=False) as d:
            assert str(d["raw_sha256"])==receipt["raw_sha256"]
            frames=[]
            for pair in d["rgb"]:
                assert pair.shape==(2,256,256,3)
                side=np.concatenate(pair,axis=1)
                buffer=io.BytesIO()
                Image.fromarray(side).save(buffer,format="JPEG",quality=92)
                frames.append("data:image/jpeg;base64,"+base64.b64encode(buffer.getvalue()).decode())
            scenes.append(dict(title=title,frames=frames,ticks=d["ticks"].tolist(),open=d["launch_tick"].tolist(),
                               solved=bool(d["goal"]),steps=len(d["actions"]),instruction=str(d["instruction"]),
                               raw_sha256=receipt["raw_sha256"],initial_sha256=receipt["initial_sha256"]))
    assert len({s["initial_sha256"] for s in scenes})==1
    payload=json.dumps(scenes).replace("</","<\\/")
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Three physical policies on the same LIBERO start</title><style>
*{box-sizing:border-box}body{max-width:1250px;margin:0 auto;padding:clamp(14px,3vw,48px);font:17px/1.5 system-ui,sans-serif;color:#193239;background:#f6f5ef}
h1{line-height:1.1;font-size:clamp(30px,4vw,52px);max-width:850px;margin:0 0 10px}p{max-width:880px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:12px}
article{padding:12px;border:1px solid #b6c5c3;background:white}h2{font-size:18px;min-height:50px;margin:0 0 8px}
img{display:block;width:100%;height:auto}button{font:inherit;background:#184b4e;color:white;border:0;border-radius:4px;padding:6px 13px;cursor:pointer}input{width:min(620px,92%);accent-color:#184b4e}
.controls{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:16px 0}.status{font-variant-numeric:tabular-nums;margin-top:8px}.label{font-size:14px;color:#425c63}small{display:block;margin-top:18px}
</style><h1>Three physical policies on the same LIBERO start</h1><p id="instruction"></p>
<p>Spatial task 0, placement 17, after 2,048 supervised updates. Each pair shows the actual exterior and wrist views every five controls and at termination. After a run ends, its last frame stays visible.</p>
<div class="controls"><button id="play">Play</button><label for="tick">Physical control</label><input id="tick" type="range" min="0" step="1"><output id="clock"></output></div><main></main>
<small>Playback uses JPEG previews of the archived 256 × 256 native images. The full lossless sensor pairs, actions and query times are retained in each arm’s gallery NPZ.</small><script>
const scenes=PAYLOAD, slider=document.querySelector('#tick'), clock=document.querySelector('#clock'), play=document.querySelector('#play');
document.querySelector('#instruction').textContent=scenes[0].instruction;
const end=Math.max(...scenes.map(s=>s.steps));slider.max=end;slider.value=0;
for(const s of scenes){const a=document.createElement('article'),h=document.createElement('h2'),im=document.createElement('img'),st=document.createElement('div');
h.textContent=s.title;im.alt=s.title+' exterior and wrist observations';st.className='status';a.append(h,im,st);document.querySelector('main').append(a);s.im=im;s.status=st;}
function show(){let t=Number(slider.value);clock.textContent=t+' / '+end;for(const s of scenes){let i=s.ticks.findLastIndex(x=>x<=t);s.im.src=s.frames[i];
let displayed=s.ticks[i], launches=s.open.filter(x=>x<=Math.min(t,s.steps-1));s.status.textContent=t>=s.steps?(s.solved?'Official goal achieved':'Horizon reached without the official goal')+' at '+s.steps:'Frame '+displayed+' · '+launches.length+' plans issued · latest opening '+launches.at(-1);}}
let timer=null;function stop(){clearInterval(timer);timer=null;play.textContent='Play';}play.onclick=()=>{if(timer){stop();return}if(Number(slider.value)>=end)slider.value=0;
play.textContent='Pause';timer=setInterval(()=>{slider.value=Math.min(end,Number(slider.value)+1);show();if(Number(slider.value)>=end)stop()},50)};slider.oninput=show;show();
</script></html>'''.replace("PAYLOAD",payload)
    if baseline_only:
        page=page.replace("Three physical policies on the same LIBERO start","Ordinary π0.5 on a registered LIBERO start")
        page=page.replace("Each pair shows the actual exterior and wrist views every five controls and at termination. After a run ends, its last frame stays visible.",
                          "The two views show the actual exterior and wrist observations every five controls and at termination. The counter shows when the ordinary model issued each plan.")
    out=root/"native/gallery/index.html";out.write_text(page)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path)
    print(render(p.parse_args().root))
