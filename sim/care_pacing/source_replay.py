"""Render visibly different physical rate controls before the held-out actuator fit."""
from pathlib import Path
import numpy as np
import report
from register import ROOT,cases,seal,sha


def source_replay():
    before=ROOT/'calibration/branches';viewer=ROOT/'source_replay';clips=[]
    for c in cases('calibration'):
        files={m:before/(c['id']+'_fixed-'+m+'.npz')for m in ('normal','slow','hold')}
        with np.load(files['normal'])as n,np.load(files['hold'])as h:
            if int(n['goal'])>int(h['goal']):break
    links=[]
    for k,p in files.items():
        report.locate=lambda row:p
        dest=viewer/(k+'.mp4');report.film({},dest)
        with np.load(p)as z:
            clips.append(dict(rate=k,goal=int(z['goal']),ticks=int(z['steps']),queries=len(z['launch']),native_sha=sha(p),movie_sha=sha(dest)))
            links.append(f'<article><h2>{k.title()} · {int(z["goal"])}/1 goal</h2><video controls playsinline src="{k}.mp4"></video><p>{int(z["steps"])} native controls · {len(z["launch"])} paid plans</p></article>')
    seal(viewer/'selection.json',dict(rule='First source calibration case where ordinary solved and constant holds failed',case=c['id'],clips=clips))
    (viewer/'index.html').write_text('<html lang="en"><meta charset="utf-8"><title>Pacing calibration replays</title><meta name="viewport" content="width=device-width"><style>body{font:16px/1.5 system-ui;max-width:1000px;margin:35px auto;padding:0 16px;color:#1a333e}section{display:flex;gap:12px;flex-wrap:wrap}article{flex:1;min-width:240px}video{width:100%}h2{font-size:1rem}</style><h1>What changes when the same robot slows its plan?</h1><p>Three recorded simulator episodes start from the same layout and use the same actor and ten-tick plan queries. The first changes no commands. The second advances half a planned step per physical tick during each four-tick pulse. The third sends zero incremental arm commands and retains its previous jaw command during the pulse.</p><p>'+c['id']+' is the first registered calibration start where the ordinary actor solves the task and repeated holds lose it. These examples demonstrate the actuator; the held-out learned accuracy is measured separately.</p><section>'+''.join(links)+'</section></html>')

if __name__=='__main__':source_replay()
