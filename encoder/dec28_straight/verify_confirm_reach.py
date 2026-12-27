"""Independently check the full target roster, primary statistics and offline browser."""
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


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main(root):
    out=root/'confirm_reach';p=json.loads((out/'protocol.json').read_text());lock=json.loads((out/'native_lock.json').read_text());r=json.loads((out/'results.json').read_text())
    old=json.loads((root/'closed_reach/protocol.json').read_text());excluded={c['task'] for c in old['cases'] if c['suite']=='90'}
    assert {c['task'] for c in p['cases']}==set(range(90))-excluded and len(excluded)==12
    assert len(p['cases'])==78 and len(lock['files'])==156 and r['lock']==sha(out/'native_lock.json')
    assert sha(root/'closed_reach/bank.npz')==p['bank'] and p['servo']==sha(Path(__file__).with_name('closed_reach.py'))
    assert p['native_source']==sha(Path(__file__).with_name('confirm_reach_native.py'))
    assert p['camera_runtime']['source']==sha(Path(__file__).with_name('offgrid_stream.py'))
    roster=json.loads((out/'roster.json').read_text());catalog=root.parent/'dec28_servo/task_metadata.json';assert roster['catalog']==sha(catalog)
    parsed=json.loads((out/'bddl_overlap.json').read_text());assert parsed['archive']==sha(out/'task_definitions.tar.gz') and parsed['all_supplied_byte_hashes_checked']==130
    assert parsed['roster']==sha(out/'roster.json') and parsed['counts']['previous_test']['setup_only']==41
    check=[];camera={};origins=set();goals=set()
    for c in p['cases']:
        values=[]
        for g in range(2):
            name=c['key']+f'_g{g}';path=out/'scenes'/(name+'.npz');assert sha(path)==lock['files'][path.name]
            with np.load(path,allow_pickle=False) as f:
                assert np.array_equal(f['reference_images'],f['rgb'][2]) and np.array_equal(f['reference_q'],f['q'][2])
                target=f['reference_q'][-1,:3].astype('float64');d,i=np.linalg.norm(f['q'][:2,-1,:3].astype('float64')-target,axis=1)*1000
                values.append([i-d,float(i<=10)-float(d<=10),d,i]);origins.add(str(f['fork']));goals.add(str(f['goal_frame_sha']));camera=json.loads(str(f['camera']))
        check.append(np.mean(values,axis=0))
    check=np.array(check)
    assert len(origins)==78 and np.isclose(check[:,0].mean(),r['paired']['final']['task_weighted_mean'],atol=1e-10)
    assert np.isclose(check[:,1].mean(),r['paired']['within10']['task_weighted_mean'],atol=1e-12)
    assert len(r['paired']['final']['clusters']['instruction']['groups'])==65 and len(r['paired']['final']['clusters']['scene']['groups'])==20
    with tempfile.TemporaryDirectory(dir=out) as profile:
        proc=subprocess.Popen(['google-chrome','--headless=new','--no-sandbox','--disable-gpu','--disable-background-networking','--no-first-run','--remote-allow-origins=*','--remote-debugging-port=0','--window-size=1480,1120','--user-data-dir='+profile,(out/'index.html').as_uri()],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            portfile=Path(profile)/'DevToolsActivePort'
            for _ in range(150):
                if portfile.exists():break
                time.sleep(.1)
            port=portfile.read_text().splitlines()[0]
            tabs=json.load(urllib.request.urlopen('http://localhost:'+port+'/json/list'));tab=next(t for t in tabs if t['url'].startswith('file:'))
            ws=websocket.create_connection(tab['webSocketDebuggerUrl'],timeout=20,suppress_origin=True);serial=0
            def cmd(method,args):
                nonlocal serial
                serial+=1;ws.send(json.dumps(dict(id=serial,method=method,params=args)))
                while True:
                    ans=json.loads(ws.recv())
                    if ans.get('id')==serial:return ans['result']
            def ev(expr):
                ret=cmd('Runtime.evaluate',dict(expression=expr,returnByValue=True));assert 'exceptionDetails' not in ret,ret;return ret['result'].get('value')
            def ready():
                for _ in range(200):
                    if ev("document.body?.dataset.ready==='yes'"):return
                    time.sleep(.1)
                raise ValueError('confirmation page did not decode')
            ready();view=ev("({tasks:q('#case').options.length,goals:q('#goal').length,roster:q('#roster tbody').rows.length,clusters:q('#contexts tbody').rows.length,worst:q('#bad0 tbody').rows.length+q('#bad1 tbody').rows.length})");assert view==dict(tasks=78,goals=2,roster=78,clusters=4,worst=10),view
            ev("q('#case').selectedIndex=77;fillGoals();q('#goal').value=1;select();true");ready()
            ev("q('#time').value=3;update();true");assert ev("q('#tick').textContent")=='24'
            ev("q('#bad1 button').click();true");ready()
            final=ev("({key:q('#case').value,goal:q('#goal').value,error:q('#ie').textContent,w:sheet.naturalWidth,h:sheet.naturalHeight})");assert final['w']==720 and final['h']==432 and r['tails']['inertia']['worst'][0]['key']==final['key']+'_g'+final['goal']
            ev("q('#case').selectedIndex=0;fillGoals();select();true");ready();screen=cmd('Page.captureScreenshot',dict(format='png'));(out/'browser.png').write_bytes(base64.b64decode(screen['data']));ws.close()
        finally:proc.terminate();proc.wait(timeout=15)
    evidence=dict(registered_tasks=78,registered_goals=156,native_policy_and_reference_replay=468,native_including_goal_generation=624,duplicates_missing=0,
      distinct_independent_prefix_fingerprints=len(origins),distinct_goal_images=len(goals),primary_recomputed=float(check[:,0].mean()),hit_delta_recomputed=float(check[:,1].mean()),
      tasks_excluded=sorted(excluded),browser=view,worst_goal_replay=final,native_lock=sha(out/'native_lock.json'),index=sha(out/'index.html'),figure=sha(out/'confirmation.pdf'),camera=camera)
    (out/'verification.json').write_text(json.dumps(evidence,indent=2));print({k:v for k,v in evidence.items() if k!='camera'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);main(p.parse_args().root)

