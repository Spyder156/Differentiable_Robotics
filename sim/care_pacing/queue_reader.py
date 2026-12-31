"""Export the paired sensor and remaining-plan evidence from the independent 11/41 study."""
import json
import hashlib
import zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import report
from lineage import arrays,pair
from queue_protocol import QROOT
from register import sha,seal


def render():
    verified=json.loads((QROOT/'test/verified.json').read_text());base=QROOT/'test/branches';out=QROOT/'reader';out.mkdir(exist_ok=True)
    rows=verified['rows'];models=['wall_original','queue_original','queue_normal','queue_fixedfit','queue_geomfit']
    names=['Wall-time queue, frozen pacing','Actual queue, frozen pacing','Actual queue, normal speed','Actual queue, fixed-calendar training','Actual queue, geometric-calendar training']
    idx={k:{r['id']:r for r in rows[k]}for k in models};ids=sorted(idx[models[0]])
    result={}
    for a,b in [(models[1],models[0]),(models[4],models[3])]:
        result[a+'__'+b]={cid:pair(arrays(base/(cid+'_'+a+'.npz')),arrays(base/(cid+'_'+b+'.npz')))for cid in ids}
    seal(QROOT/'lineage.json',result)
    diag=verified['queue_diagnostics']['wall_original'];byid={r['id']:r for r in diag}
    # Pick the earliest-identified case with a shadow flip, then the first opposite outcome if available.
    selected=[next((i for i in ids if byid[i]['flipped']),ids[0])]
    for sign in (1,-1):
        match=next((i for i in ids if idx[models[1]][i]['success']-idx[models[0]][i]['success']==sign and i not in selected),None)
        if match:selected.append(match)
    section=[];labels=[]
    for tag,name in zip(models,names):
        s=verified['totals'][tag];rr=rows[tag];n=sum(r['steps']for r in rr);calls=sum(r['calls']for r in rr)
        labels.append(f'<tr><td>{name}</td><td>{s["goals"]}/{len(rr)}</td><td>{sum(r["lift"] or 0 for r in rr)}/{sum(r["targets"]>0 for r in rr)}</td><td>{calls:,}</td><td>{100*calls/n:.2f}</td><td>{s["flipped"]:,}/{s["unforced"]:,}</td></tr>')
    report.locate=lambda r:base/(r['id']+'_'+r['arm']+'.npz')
    for cid in selected:
        clips=[]
        for tag,name in zip(models[:2],names):
            f=out/(cid+'_'+tag+'.mp4');report.film(idx[tag][cid],f);clips.append(f'<figure><figcaption>{name}</figcaption><video controls preload="metadata" src="{f.name}"></video></figure>')
        with np.load(base/(cid+'_wall_original.npz'))as z:
            t=np.arange(int(z['steps']));mask=z['choice_time']&(t%20<15);wall=z['wall_margin'];actual=z['queue_margin'];first=byid[cid]['first_flip'];center=first if first is not None else int(z['steps'])//2
            area=(t>=center-20)&(t<=center+30);fig,axes=plt.subplots(2,1,figsize=(9,4),sharex=True,layout='constrained');axes[0].plot(t[area],z['age_before'][area],label='Physical age');axes[0].plot(t[area],z['phase_before'][area],label='Executed plan phase');axes[0].set_ylabel('Controls');axes[0].legend(ncol=2)
            at=mask&area;axes[1].plot(t[at],wall[at],'o-',label='Wall-time queue');axes[1].plot(t[at],actual[at],'x--',label='Actual queue');axes[1].axhline(0,c='black',lw=.8);axes[1].legend(ncol=2);axes[1].set(xlabel='Physical control tick',ylabel='Refresh margin');fig.savefig(out/(cid+'.png'),dpi=140);plt.close(fig)
        section.append(f'<h3>{cid}</h3><div>{"".join(clips)}</div><img src="{cid}.png" alt="Executed phase and shadow renewal scores on identical observations">')
    heading='<meta charset="utf-8"><title>Which commands remain?</title><style>body{max-width:950px;margin:35px auto;padding:0 18px;font:16px/1.5 system-ui}table{border-collapse:collapse;width:100%}td,th{padding:.5em;text-align:right;border-bottom:1px solid #ddd}td:first-child{text-align:left}div{display:flex;gap:12px}figure{margin:0;flex:1}video,img{width:100%}</style>'
    (out/'index.html').write_text(heading+'<h1>Which commands remain after the robot slows?</h1><p>Both clocks use the same physical observations and frozen motor. One clock indexes the proposal by elapsed time. The other reconstructs each remaining command from the executed phase and the committed four-control pulse. Each completed twenty-control block still incurs exactly two plan calls.</p><table><tr><th>Policy</th><th>Official goals</th><th>Target lifts</th><th>Calls</th><th>Calls / 100 ticks</th><th>Shadow flips / eligible ticks</th></tr>'+''.join(labels)+'</table><p>The last column counts differing refresh decisions on a common arrived observation, excluding mandatory deadlines. Neighboring observations in one episode are correlated. Target lifts require bilateral grasp and a measured rise above 25 mm. All five treatments ran on the same 80 official initial states.</p><h2>Matched physical trials</h2><p>The films show the first enrolled case with a shadow decision reversal, followed by the first distinct case in each direction of an actual terminal outcome change where available.</p>'+''.join(section)+'<p><a href="../test/verified.json">All trajectories and paired task-cluster intervals</a> · <a href="../lineage.json">Common action and camera prefixes</a> · <a href="../protocol.json">Registered conditions</a></p>')
    files=list(out.glob('*'))+[QROOT/n for n in ('protocol.json','normal_parity.json','second.pt','second_lock.json','lineage.json','verified.json','train_verified.json','validation_verified.json')]
    for part in ('shadow','train','validation','test'):files.extend(QROOT/part/n for n in ('verified.json','lock.json','collected.json','transport.jsonl'))
    dest=QROOT/'queue_evidence.zip'
    with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3)as pack:
        for f in files:pack.write(f,str(f.relative_to(QROOT)))
    with zipfile.ZipFile(dest)as pack:
        assert pack.testzip() is None
        for f in files:assert hashlib.sha256(pack.read(str(f.relative_to(QROOT)))).hexdigest()==sha(f)
    seal(QROOT/'reader_verified.json',dict(bundle=sha(dest),reader=sha(out/'index.html'),examples=selected,files=len(files)))

if __name__=='__main__':render()
