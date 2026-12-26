"""Render native visual histories with the learned signed decision plane on shared axes."""
import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image


def uri(rgb):
    buf=io.BytesIO()
    Image.fromarray(rgb).save(buf,format='WEBP',quality=78)
    return 'data:image/webp;base64,'+base64.b64encode(buf.getvalue()).decode()


def build(root):
    rows=[]
    with np.load(root/'seed11_planes.npz') as data:
        for index,prefix in enumerate(data['prefix_id']):
            uid=str(prefix)
            outcome=json.loads((root/'prefixes'/(uid+'.json')).read_text())
            row=dict(id=uid,condition=outcome['condition'],lift=outcome['lift_m'],result=outcome['success'],
                     rgb=[uri(x) for x in data['rgb'][index]])
            for key in ('paired','standalone'):
                row[key]=dict(plane=data[key+'_geometry_plane'][index].round(6).tolist(),
                              turn=data[key+'_geometry_score'][index].round(5).tolist(),
                              direct=data[key+'_scalar_score'][index].round(5).tolist())
            rows.append(row)
        ticks=data['native_ticks'].tolist()
        score_ticks=data['score_ticks'].tolist()
    template="""<!doctype html><html lang="en"><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>What changed when the fingers closed?</title><style>
    *{box-sizing:border-box}body{margin:24px auto;padding:0 18px;max-width:1040px;background:#faf9f2;color:#163c36;font:16px/1.55 system-ui}h1,h2{font-family:Georgia,serif;font-weight:500}h1{font-size:clamp(30px,5vw,48px);line-height:1.05}h2{font-size:22px}p{max-width:85ch}label{display:inline-block;margin:5px 14px 10px 0}select,button{font:inherit}input{width:min(48vw,480px);vertical-align:middle}main{display:grid;grid-template-columns:repeat(2,minmax(216px,1fr));gap:16px}section{background:#eef0e8;padding:14px}img,svg{width:100%;height:auto;display:block}strong{color:#245c52}td,th{text-align:left;padding:3px 14px 3px 0}table{border-collapse:collapse}footer{margin:16px 0;font-size:.9rem}@media(max-width:600px){main{grid-template-columns:1fr}}</style>
    <h1>What changed when the fingers closed?</h1><p>Play one simulated grasp twice in the same learned space. The camera, gripper readings and motion are identical for both paths. Only the requested mug changes. Each path is the actual two-dimensional projection that the signed controller uses to make a retry decision.</p>
    <label>Physical start <select id="case"></select></label><label>Training objective <select id="fit"><option value="standalone">Individual placement payoff</option><option value="paired">Placement payoff and within-start ranking</option></select></label><br>
    <label>Native control <input id="step" type="range" value="0" min="0" max="15" step="1"> <output id="tick"></output></label><button id="play">Play</button>
    <main><section><h2>Robot camera</h2><img id="rgb" alt="Simulated external camera at the selected control"><p id="stage"></p></section>
    <section><h2>Same grasp, two goals</h2><svg id="plot" viewBox="0 0 300 264" aria-label="Signed policy paths on shared learned coordinates"></svg><strong style="color:#166b86">Blue · white mug</strong> &nbsp; <strong style="color:#b13e3e">Red · red mug</strong><p>Circles mark the current state. The axes and scale stay fixed across all starts and goals within each training objective.</p></section></main>
    <h2>What the gate reads</h2><div id="readout"></div><p>The signed score is the oriented change between two consecutive directions on this plane. The direct gate reads the recurrent state of its separately trained model. Higher scores favor retry. Scores from different heads have separate calibrations.</p>
    <h2>What physically happened</h2><p id="result"></p><footer>Seed 11. Eight independently drawn scene states crossed with four approach/color combinations and three conditions. Camera frames occur every two native controls. The retry executor receives the requested mug position after the gate chooses retry.</footer>
    <script>const rows=ROWS,ticks=TICKS,st=SCORE_TICKS;const $=id=>document.getElementById(id),sel=$('case'),f=$('fit'),s=$('step'),colors=['#166b86','#b13e3e'];
    for(let [i,a] of rows.entries())sel.add(new Option(a.id.replaceAll('_',' · '),i));
    const bounds={};for(let m of ['paired','standalone']){let ps=rows.flatMap(r=>r[m].plane.flat()),xs=ps.map(p=>p[0]),ys=ps.map(p=>p[1]);let x0=Math.min(...xs),x1=Math.max(...xs),y0=Math.min(...ys),y1=Math.max(...ys);bounds[m]=[(x0+x1)/2,(y0+y1)/2,Math.max(x1-x0,y1-y0,1e-7)*1.14];}
    let timer;function stop(){clearInterval(timer);timer=null;$('play').textContent='Play';}
    function draw(){const row=rows[+sel.value],i=+s.value,t=ticks[i],m=f.value,model=row[m],b=bounds[m],j=st.indexOf(t);$('tick').value=t;$('rgb').src=row.rgb[i];$('stage').textContent=t<59?'Before the first commanded finger closure.':t===59?'First commanded finger closure.':'After the first commanded finger closure.';
    const xy=p=>[150+(p[0]-b[0])*235/b[2],132-(p[1]-b[1])*235/b[2]];let svg='<rect x="1" y="1" width="298" height="262" fill="#fcfbf5" stroke="#abbeb2"/>';
    for(let g=0;g<2;g++){let pts=model.plane[g].slice(0,i+1).map(xy),at=pts.at(-1);svg+='<polyline fill="none" stroke="'+colors[g]+'" stroke-width="2.1" points="'+pts.map(p=>p.join(',')).join(' ')+'"/><circle fill="'+colors[g]+'" cx="'+at[0]+'" cy="'+at[1]+'" r="'+(g?3.5:5)+'"/>';}
    $('plot').innerHTML=svg;$('readout').innerHTML=j<0?'The gate needs five sampled states before its first turn.':'<table><tr><th>Requested mug</th><th>Signed turn</th><th>Direct gate</th></tr>'+['White','Red'].map((g,k)=>'<tr><td>'+g+'</td><td>'+model.turn[k][j].toFixed(3)+'</td><td>'+model.direct[k][j].toFixed(3)+'</td></tr>').join('')+'</table>';
    let names=['white','red'];$('result').textContent='Observed lift at the decision: '+names.map((n,j)=>n+' '+(row.lift[j]*100).toFixed(1)+' cm').join(', ')+'. Continue placed '+(names.filter((n,j)=>row.result[0][j]).join(' and ')||'neither mug')+'. A target-specific retry placed the white mug '+(row.result[1][0]?'successfully':'unsuccessfully')+' and the red mug '+(row.result[2][1]?'successfully':'unsuccessfully')+'.';}
    $('play').onclick=()=>{if(timer){stop();return;}if(+s.value===15)s.value=0;draw();$('play').textContent='Pause';timer=setInterval(()=>{if(+s.value===15){stop();return;}s.value=+s.value+1;draw();},280);};s.oninput=draw;f.onchange=draw;sel.onchange=()=>{stop();s.value=0;draw();};draw();</script></html>"""
    (root/'turns.html').write_text(template.replace('SCORE_TICKS',json.dumps(score_ticks)).replace('TICKS',json.dumps(ticks)).replace('ROWS',json.dumps(rows,separators=(',',':'))))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    build(parser.parse_args().root)
