"""Reuse the tested standalone visual-goal interface with its fresh native records."""
from pathlib import Path
import json,sys
import numpy as np
from make_view import photo
def run(root):
    d=root/'fresh_plates/destination'
    with np.load(d/'reference_v2.npz')as f:refs=[photo(f[k])for k in ['alpha','beta']]
    items=[]
    for p in sorted((d/'test').glob('*.json')):
        r=json.loads(p.read_text());arms=[]
        for j in [0,1]:
            a=r['destinations'][j]
            with np.load(p.with_name(p.stem+f'_d{j}.npz'))as f:arms.append(dict(rgb=[photo(v)for v in f['rgb']],outcome=a['on_plates'],abstained=a['decision_status']=='abstained'))
        items.append(dict(id=r['digest'][:8]+' · '+p.stem,mug=['white','red'][r['mug']],arms=arms))
    html=(root/'destination/visual_goal.html').read_text();key='<script>const items=';beg,sep,js=html.partition(key);assert sep
    _,sep,tail=js.partition(',sel=document.querySelector');assert sep
    h,sep,tt=tail.partition("document.getElementById('summary').textContent=");assert sep
    _,sep,t=tt.partition(';function draw()');assert sep
    res=json.loads((d/'results.json').read_text())['summary']['all']
    top=f"Fresh eight-layout replication. {res['correct']}/64 placements followed the photographed destination; always supplying blue solves {res['constant_alpha']}/64. Both plates were on the tabletop at every decision."
    (d/'visual_goal.html').write_text(beg+key+json.dumps(items,separators=(',',':'))+',refs='+json.dumps(refs)+',sel=document.querySelector'+h+"document.getElementById('summary').textContent="+json.dumps(top)+';function draw()'+t)
if __name__=='__main__':run(Path(sys.argv[1]))
