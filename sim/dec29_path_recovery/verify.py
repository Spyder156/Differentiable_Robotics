"""Independently check every native result, placement readout and interactive scene."""
import argparse,base64,csv,hashlib,json,subprocess,tempfile,time,urllib.request
from pathlib import Path
import numpy as np
import websocket
from protocol import sha,write

def browser(root):
    with tempfile.TemporaryDirectory(dir=root) as profile:
        proc=subprocess.Popen(['google-chrome','--headless=new','--no-sandbox','--disable-gpu','--disable-background-networking','--no-first-run','--remote-allow-origins=*','--remote-debugging-port=0','--window-size=1460,1100','--user-data-dir='+profile,(root/'index.html').as_uri()],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            portfile=Path(profile)/'DevToolsActivePort'
            for _ in range(200):
                if portfile.exists():break
                time.sleep(.1)
            port=portfile.read_text().splitlines()[0];tabs=json.load(urllib.request.urlopen('http://localhost:'+port+'/json/list'));url=next(t['webSocketDebuggerUrl'] for t in tabs if t['url'].startswith('file:'))
            ws=websocket.create_connection(url,timeout=20,suppress_origin=True);serial=0
            def cmd(m,p):
                nonlocal serial
                serial+=1;ws.send(json.dumps(dict(method=m,params=p,id=serial)))
                while True:
                    a=json.loads(ws.recv())
                    if a.get('id')==serial:return a['result']
            def ev(s):
                r=cmd('Runtime.evaluate',dict(expression=s,returnByValue=True));assert 'exceptionDetails' not in r,r;return r['result'].get('value')
            def ready():
                for _ in range(200):
                    if ev("document.body?.dataset.ready==='yes'"):return
                    time.sleep(.1)
                raise ValueError('Native image sheet did not decode')
            ready();initial=ev("({cases:q('#case').length,physical:q('#physical').length,models:q('#method').length,branches:q('#choice').length,trace:!q('#traces').hidden,rows:q('#scores tbody').rows.length,knownWitness:A.witness})")
            assert initial==dict(cases=96,physical=2,models=5,branches=5,trace=True,rows=7,knownWitness=True),initial
            ev("q('#choice').value=3;q('#time').value=11;drawNative();true");assert '12 / 12' in ev("q('#tick').textContent")
            ev("q('#physical').value='new_task';populate();true");ready();ev("q('#case').selectedIndex=95;chooseCase();true");ready()
            ev("q('#cohort').value='new_task';q('#size').value='quarter';totals();chooseModel();true");last=ev("({name:C.id,w:im.naturalWidth,h:im.naturalHeight,prior:q('#traces').hidden,branches:q('#branches tbody').rows.length})");assert last['name']=='new_task_g23_r3' and last['w']==512 and last['h']==768 and last['prior'] and last['branches']==5,last
            ev("q('#size').value='full';q('#case').selectedIndex=0;totals();chooseCase();true");ready();shot=cmd('Page.captureScreenshot',dict(format='png'));(root/'browser.png').write_bytes(base64.b64decode(shot['data']));ws.close()
        finally:proc.terminate();proc.wait(timeout=15)
    return dict(first=initial,last=last)

def run(root):
    r=json.loads((root/'results.json').read_text());lock=json.loads((root/'choice_lock.json').read_text());train=json.loads((root/'fit_lock.json').read_text());native=json.loads((root/'native_matrix.json').read_text());plan=json.loads((root/'protocol.json').read_text())
    assert len(train['models'])==30 and lock['choices']==sha(root/'choices.jsonl') and r['choice_lock']==sha(root/'choice_lock.json') and r['native_lock']==sha(root/'native_matrix.json')
    assert len(train['full_and_quarter_source_ids']['full'])==240 and len(train['full_and_quarter_source_ids']['quarter'])==60
    for name,h in train['models'].items():
        p=root/'models'/(name+'.pt');m=json.loads(p.with_suffix('.json').read_text());assert h==sha(p)==m['checkpoint'] and m['updates']==400 and m['max_future_leak']<2e-6
    cases={c['key']:c for c in plan['cases']};phashes=set()
    for key,c in cases.items():
        obs=root/'observations'/(key+'.npz');pay=root/'outcomes'/(key+'.npz');ev=native['fingerprints'][key]
        assert sha(obs)==ev['observations'] and sha(pay)==ev['native_outcomes']
        with np.load(obs) as o,np.load(pay) as p,np.load(root/'fresh_features'/(key+'.npz')) as z:
            assert z['x'].shape==(39,559) and np.array_equal(o['native_hashes'],p['native_hashes']) and np.array_equal(z['native_hashes'],o['native_hashes'])
            assert native['outcomes'][key]==p['pay'].tolist() and len(p['pay'])==5;phashes.add(str(p['native_hashes'][0]))
        w=root/'witness'/(key+'.npz')
        if w.is_file():
            with np.load(w) as rep,np.load(pay) as orig:
                assert np.array_equal(rep['native_hashes'],orig['native_hashes']) and np.array_equal(rep['pay'],orig['pay']) and np.array_equal(rep['rgb'][:,::3],orig['frames'])
    assert len(phashes)==192 and len(list((root/'witness').glob('*.npz')))==8
    assert sha(root/'dimensionality.json')==lock['rank'] and sha(root/'fresh.npz')==lock['test_inputs']['fresh']
    counts={};calls={};fives={};rows=0
    with (root/'policy_matrix.csv').open() as f:
        for item in csv.DictReader(f):
            k=item['id'];g=(item['cohort'],item['model']);a=int(item['option']);success=native['outcomes'][k][a];assert success==int(item['placed'])
            counts[g]=counts.get(g,0)+success;calls[g]=calls.get(g,0)+int(a>0);fives[g]=fives.get(g,0)+native['outcomes'][k][3 if a else 0];rows+=1
    for (tag,name),n in counts.items():
        check=r['policies'][tag][name];assert n==check['placed'] and calls[tag,name]==check['calls']==48 and fives[tag,name]==check['success_same_ids_force']['5']
    assert rows==len(counts)*96
    page=browser(root);result=dict(trained_models=30,fresh_native_trials=192,fresh_native_branches=960,distinct_replayed_forks=len(phashes),legacy_reused_branches=480,
        additional_full_witness_branches=40,policies_per_cohort=len(counts)//3,policy_matrix_rows=rows,completed_data_sizes=[240,60],future_mutation_audits=lock['counterfactual_score_checks'],
        source_camera_parity=json.loads((root/'camera.json').read_text())['source_reencode_relative_rms'],reader=sha(root/'index.html'),figure=sha(root/'native_recovery.pdf'),
        fit=sha(root/'fit_lock.json'),predictions=sha(root/'choice_lock.json'),outcomes=sha(root/'native_matrix.json'),result=sha(root/'results.json'),browser=page)
    write(root/'verification.json',result);print(result,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)

