"""Independently exercise the portable native reader and all paired replay receipts."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time
import urllib.request
import numpy as np
import websocket


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(out):
    plan=json.loads((out/'protocol.json').read_text());native=json.loads((out/'native_lock.json').read_text());r=json.loads((out/'results.json').read_text())
    assert sha(out/'bank.npz')==plan['bank']==native['bank'] and sha(out/'protocol.json')==native['protocol']
    assert sha(out/'native_lock.json')==r['native_lock']
    # Recompute the primary scalar outside the code that generated the score tables.
    per_instruction={};keys=[];n=0;new_initial=set();new_forks=set()
    for case in plan['cases']:
        for j in range(4):
            key=case['key']+f'_g{j}';p=out/'scenes'/(key+'.npz')
            assert sha(p)==native['files'][p.name]
            with np.load(p,allow_pickle=False) as f:
                new_initial.add(str(f['initial']));new_forks.add(str(f['fork']))
                idx=f['arms'].tolist();goal=f['reference_q'][-1,:3].astype(float)
                points=[f['q'][idx.index(a),-1,:3].astype(float) for a in ('inertia_feedback','dino_feedback')]
                difference=1000*(np.linalg.norm(points[0]-goal)-np.linalg.norm(points[1]-goal))
                assert np.array_equal(f['reference_q'],f['q'][idx.index('replay')])
            per_instruction.setdefault((case['suite'],case['task']),[]).append(difference);n+=len(idx);keys.append(key)
    primary=np.mean([np.mean(v) for v in per_instruction.values()])
    assert n==1056 and len(keys)==176 and len(per_instruction)==22
    labels=json.loads((out/'geometry/summary.json').read_text());assert labels['decisions']==1408 and labels['selector_mismatches']==0
    expected=json.loads((out/'geometry/features.json').read_text())['files'];assert len(expected)==176
    for k,digest in expected.items():assert sha(out/'geometry'/k)==digest
    assert abs(primary-r['paired']['all']['inertia_feedback__minus__dino_feedback']['final_mm']['mean'])<1e-8
    archived={}
    for d in [out.parent/x/'scenes' for x in ('counterfactual','precision_physical','composition','feedback')]+[out.parents[1]/'dec28_clock/continuous/scenes']:
        starts=set();forks=set()
        for p in sorted(d.glob('*.npz')):
            with np.load(p,allow_pickle=False) as f:
                a=next(k for k in ('initial','start','initial_fingerprint') if k in f)
                b=next(k for k in ('fork','fork_fingerprint') if k in f)
                starts.add(str(f[a]));forks.add(str(f[b]))
        archived[d.parent.name]=dict(previous_prefixes=len(forks),shared_reset_hashes=len(starts&new_initial),shared_postprefix_hashes=len(forks&new_forks))
    assert len(new_forks)==44
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        proc=subprocess.Popen(['google-chrome','--headless=new','--no-sandbox','--disable-gpu','--disable-background-networking','--no-first-run','--remote-allow-origins=*','--remote-debugging-port=0','--window-size=1500,1100','--user-data-dir='+tmp,(out/'index.html').as_uri()],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            for _ in range(200):
                if (Path(tmp)/'DevToolsActivePort').exists():break
                time.sleep(.1)
            port=(Path(tmp)/'DevToolsActivePort').read_text().splitlines()[0]
            targets=json.load(urllib.request.urlopen('http://localhost:'+port+'/json/list'));tab=next(t for t in targets if t['type']=='page' and t['url'].startswith('file:'))
            ws=websocket.create_connection(tab['webSocketDebuggerUrl'],timeout=20,suppress_origin=True)
            seq=0
            def call(method,params):
                nonlocal seq
                seq+=1;ws.send(json.dumps(dict(id=seq,method=method,params=params)))
                while True:
                    m=json.loads(ws.recv())
                    if m.get('id')==seq:
                        if 'error' in m:raise RuntimeError(m['error'])
                        return m['result']
            def ev(expr):
                result=call('Runtime.evaluate',dict(expression=expr,returnByValue=True))
                if 'exceptionDetails' in result:raise RuntimeError(result['exceptionDetails'])
                return result['result'].get('value')
            def ready():
                for _ in range(200):
                    if ev("document.body?.dataset.ready==='yes'"):return
                    time.sleep(.1)
                raise RuntimeError('Native replay sheet did not decode')
            ready();t=ev("({starts:q('#case').options.length,goals:q('#goal').options.length,arms:q('#arm0').options.length,aggregate:q('#aggregate tbody').rows.length,task_count:q('#tasks tbody').rows.length,first_case:q('#case').value})")
            assert (t['starts'],t['goals'],t['arms'],t['aggregate'],t['task_count'])==(44,4,6,6,22)
            ev("q('#case').selectedIndex=43;q('#goal').value=3;select();true");ready()
            ev("q('#arm0').value='5';q('#arm1').value='4';q('#time').value=4;update();true")
            check=ev("({reference:q('#v0').textContent,hold:q('#v1').textContent,case:q('#case').value,w:sheet.naturalWidth,h:sheet.naturalHeight,pixel_variance:(()=>{let v=q('#cam0').getContext('2d').getImageData(0,0,144,144).data;let s=0,ss=0;for(let i=0;i<v.length;i+=4){s+=v[i];ss+=v[i]**2}return ss/(v.length/4)-(s/(v.length/4))**2})()})")
            assert '0.0 mm' in check['reference'] and check['w']==720 and check['h']==1008 and check['pixel_variance']>10
            ev("q('#time').value=1;update();true");assert ev("q('#tick').textContent")=='8'
            assert ev("!q('#visualgeometry').hidden && q('#visstep').textContent.includes('tick 8') && q('#tantext0').textContent.includes('source plane')")
            ev("q('#case').selectedIndex=0;q('#goal').value=0;q('#arm0').value=1;q('#arm1').value=0;q('#time').value=4;select();true");ready()
            shot=call('Page.captureScreenshot',dict(format='png'));(out/'browser.png').write_bytes(base64.b64decode(shot['data']));ws.close()
        finally:proc.terminate();proc.wait(timeout=15)
    receipt=dict(verified_files=len(keys),verified_trajectories=n,independent_primary_mm=primary,source_bank_sha=plan['bank'],native_lock=sha(out/'native_lock.json'),
         visual_choices_reconstructed=labels['decisions'],actual_distinct_origins=len(new_forks),previous_native_prefix_overlap=archived,html=sha(out/'index.html'),figure=sha(out/'closed_loop_reach.pdf'),browser=t,switch_final_goal=check)
    (out/'verification.json').write_text(json.dumps(receipt,indent=2));print(receipt)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);verify(p.parse_args().out)

