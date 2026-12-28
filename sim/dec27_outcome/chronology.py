"""Forecast diagnostics and a physical single-trial camera sequence for each observed outcome."""
from pathlib import Path
import json,sys,base64
from io import BytesIO
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score
root=Path(sys.argv[1]);out={};fig=[]
for path in sorted(root.glob('*_chronology.npz')):
    name=path.name.split('_')[0]
    with np.load(path) as f:
        m=f['meta'];s=f['score'][:,:-4];pred=f['forecast'][:,:-4];h=f['height'];tick=f['tick'][:-4]
        target=h[np.arange(len(h)),:,m[:,3]]
        now=target[:,4:-4]>.04;future=target[:,8:]>.04
        out[name]={}
        for label,mask in [('currently_down',~now),('currently_up',now),('first_attempt',np.broadcast_to(tick<=90,now.shape)),('second_attempt',np.broadcast_to(tick>130,now.shape))]:
            y=future[mask];out[name][label]=dict(n=int(y.size),n_positive=int(y.sum()),future_auc=float(roc_auc_score(y,pred[mask])) if len(np.unique(y))==2 else None,persistence_accuracy=float((future[mask]==now[mask]).mean()))
        if name!='geometry':continue
        represented=set()
        for i,(g,r,scenario,goal) in enumerate(m):
            aimed=(r//2)^(r%2)
            if goal!=aimed:continue
            first=h[i,44,aimed]>.04;second=h[i,-1,aimed]>.04
            kind=('Both lifts' if first and second else 'Recovered on retry' if second else 'Missed both lifts' if not first else 'Only first lift')
            if kind in represented:continue
            represented.add(kind)
            with np.load(root/'native'/f'g{g:02}_r{r}_s{scenario}.npz') as raw:
                frames=[]
                for t in [54,72,90,114,150,200,220]:
                    j=int(np.argmin(abs(raw['tick']-t)));real=int(raw['tick'][j]);k=j-4
                    image=Image.fromarray(raw['rgb'][j]);buf=BytesIO();image.save(buf,format='WEBP',quality=86)
                    url='data:image/webp;base64,'+base64.b64encode(buf.getvalue()).decode()
                    frames.append(f'<figure><img src="{url}" alt="Native external camera at control {real}"><figcaption>Control {real}<br>Target Δz {100*h[i,j,goal]:+.1f} cm<br>Turn {f["score"][i,k]:+.2f}<br>Other-goal turn {f["score"][i^1,k]:+.2f}<br>Lift in 8 controls {f["forecast"][i,k]:.0%}</figcaption></figure>')
                fig.append(f'<section><h2>{kind}</h2><p>Layout {g}, configuration {r}, intervention {scenario}. Target is the {("white","red")[goal]} mug.</p><div>'+''.join(frames)+'</div></section>')
(root/'transition_metrics.json').write_text(json.dumps(out,indent=2))
(root/'chronology.html').write_text('<!doctype html><meta charset="utf-8"><title>Signed turns across a physical lift</title><style>body{font:16px/1.5 system-ui;max-width:1200px;margin:3em auto;padding:0 1em;color:#203b38}section{border-top:1px solid #aac3bd}div{display:flex;gap:6px;overflow:auto}figure{margin:0;min-width:130px}img{width:100%}figcaption{font-size:13px}</style><h1>Signed turns across a physical lift</h1><p>The two color instructions use identical frames, controls and finger widths. Positive turn is trained to forecast the target lifting higher than the other mug eight controls later. The lift probability comes from a separate head. Each strip shows the first held-out trajectory with its observed physical outcome.</p>'+''.join(fig))
