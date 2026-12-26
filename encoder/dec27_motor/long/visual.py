"""Present exact source validation curves and paired foreign-initialization motor replays."""
from pathlib import Path
import base64
import hashlib
import io
import json
import sys
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def run(root):
    d=json.loads((root/'results.json').read_text());fig,axes=plt.subplots(1,2,figsize=(11,4.1),layout='constrained')
    colors={'act':'#aa642f','hybrid':'#336970','destination':'#5b6347','destdrop':'#785c80'}
    for kind in colors:
        for seed in (11,22):
            v=d['fit'][f'long_{kind}_{seed}']['validation'];x=list(map(int,v));y=list(v.values())
            axes[0].plot(x,y,color=colors[kind],ls='-' if seed==11 else '--',label=kind if seed==11 else None)
    axes[0].set(xlabel='Optimizer updates',ylabel='Validation normalized-action L1',title='A   Same 1,183 training demonstrations');axes[0].legend()
    arms=['act_fixed10','act_ensemble','hybrid_fixed10','hybrid_ensemble','destination_fixed10'];x=np.arange(len(arms))
    for offset,(name,color) in enumerate([('short','#ab7044'),('long','#386875')]):
        counts=[d['arms'][f'{name}_{a}']['success'] for a in arms];rect=axes[1].barh(x+offset*.32,counts,.32,color=color,label=name);axes[1].bar_label(rect)
    axes[1].set(yticks=x+.16,yticklabels=[a.replace('_',' ') for a in arms],xlim=(0,16),title='B   Native successes across eight starts × two seeds',xlabel='Successful native trajectories');axes[1].invert_yaxis();axes[1].legend()
    fig.savefig(root/'training-budget.pdf');fig.savefig(root/'training-budget.png',dpi=145);plt.close(fig)
    def image(path):return base64.b64encode(path.read_bytes()).decode()
    rows=''.join(f'<tr><td>{name}</td><td>{val["success"]}/16</td><td>{val["success_by_seed"]}</td><td>{100*val["planner_calls"]/val["applied"]:.1f}</td></tr>' for name,val in d['arms'].items())
    comp=''.join(f'<tr><td>{k}</td><td>{v["wins"]} / {v["losses"]}</td><td>{100*v["delta"]:+.1f}</td><td>{v["task_sign_flip_p"]:.3g}</td></tr>' for k,v in d['paired'].items())
    cards=''
    for su in ('object','spatial'):
        for tid in (0,4):
            for init in (7,36):
                cards+=f'<details><summary>{su} task {tid}, initial state {init}</summary>'
                for mode in ['short_act_fixed10','long_act_fixed10','short_hybrid_fixed10','long_hybrid_fixed10','short_destination_fixed10','long_destination_fixed10','long_destdrop_fixed10']:
                    with np.load(root/'rows'/f'{mode}_11_{su}_{tid}_{init}.npz') as o:
                        frames=o['rgb'][np.linspace(0,len(o['rgb'])-1,5).astype(int)];im=Image.fromarray(np.concatenate(frames,axis=1));buf=io.BytesIO();im.save(buf,format='WEBP',quality=80)
                        cards+=f'<p>{mode} · {int(o["steps"])} controls · {"success" if bool(o["success"]) else "failure"}</p><img alt="Actual simulator frames" src="data:image/webp;base64,{base64.b64encode(buf.getvalue()).decode()}">'
                cards+='</details>'
    page='<!doctype html><meta charset=utf-8><title>Fivefold motor training</title><style>body{max-width:1000px;margin:auto;padding:20px;font:16px/1.55 system-ui}img{width:100%}th,td{padding:5px;text-align:left}details{padding:6px}</style><h1>What changes after five times as much motor training?</h1><p>Both training budgets use identical demonstrations and evaluation inputs. Six original checkpoints and their extended variants share architecture and initialization. Validation selects the checkpoint. A separately trained destination controller drops the preceding command input on 60% of training windows and receives the normal prior robot command at test time.</p>'
    page+=f'<img alt="Training curves and true rollout counts" src="data:image/png;base64,{image(root/"training-budget.png")}"><table><tr><th>Motor</th><th>Successes</th><th>Fit seeds 11, 22 (8 each)</th><th>Calls/100 controls</th></tr>{rows}</table><h2>Paired comparisons</h2><table><tr><th>First versus second</th><th>Wins/losses</th><th>Difference, pp</th><th>Four-task exact sign-flip p</th></tr>{comp}</table><h2>Short versus long actual rollouts</h2><p>Each panel uses one matched simulator initialization and training seed 11. The five equally spaced frames include both endpoints.</p>'+cards
    (root/'index.html').write_text(page)
    p=root/'training-budget-evidence.zip'
    with ZipFile(p,'w',ZIP_DEFLATED) as z:
        for name in ('index.html','training-budget.pdf','training-budget.png','results.json','native-checksums.json','code/PROTOCOL.md'):z.write(root/name,name)
    with ZipFile(p) as z:assert z.testzip() is None
    (root/'verified.json').write_text(json.dumps(dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size,native_traces=176),indent=2))


if __name__=='__main__':run(Path(sys.argv[1]))
