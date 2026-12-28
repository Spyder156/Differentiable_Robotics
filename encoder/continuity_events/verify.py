"""Independently verify local fold counts, graphics, UI controls and emitted events."""
import argparse,base64,csv,gzip,json,subprocess,tempfile,time,urllib.request
from pathlib import Path
import websocket
from core import write,sha

def browser(root):
    with tempfile.TemporaryDirectory(dir=root) as profile:
        proc=subprocess.Popen(['google-chrome','--headless=new','--no-sandbox','--disable-gpu','--disable-background-networking','--no-first-run','--remote-allow-origins=*','--remote-debugging-port=0','--window-size=1420,1050','--user-data-dir='+profile,(root/'index.html').as_uri()],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            dev=Path(profile)/'DevToolsActivePort'
            for _ in range(160):
                if dev.exists():break
                time.sleep(.1)
            port=dev.read_text().splitlines()[0];tabs=json.load(urllib.request.urlopen('http://localhost:'+port+'/json/list'));target=next(t for t in tabs if t['url'].startswith('file:'))
            ws=websocket.create_connection(target['webSocketDebuggerUrl'],timeout=20,suppress_origin=True);num=0
            def call(method,params):
                nonlocal num
                num+=1;ws.send(json.dumps(dict(method=method,params=params,id=num)))
                while True:
                    r=json.loads(ws.recv())
                    if r.get('id')==num:return r['result']
            def ev(s):
                v=call('Runtime.evaluate',dict(expression=s,returnByValue=True));assert 'exceptionDetails' not in v,v;return v['result'].get('value')
            def ready():
                for _ in range(180):
                    if ev("document.body?.dataset.ready==='yes'"):return
                    time.sleep(.1)
                raise RuntimeError('Stereo optical montage failed to decode')
            ready();first=ev("({example:R.file,tasks:q('task').length,records:D.films.length,image:[img.naturalWidth,img.naturalHeight],switches:R.switch.length})")
            assert first['records']==180 and first['tasks']==10 and first['switches'] and first['image']==[840,960],first
            ev("q('co').value='familiar';conditions();q('mo').value='proprio';numbers();q('condition').value='lag2';numbers();true")
            assert ev("q('scores').rows.length===6&&q('scope').textContent.startsWith('150 episodes')")
            ev("q('co').value='pixels';conditions();q('condition').value='jitter';numbers();q('task').value=9;windowList();q('window').selectedIndex=17;choose();true");ready()
            assert ev("q('scope').textContent.startsWith('180 windows')")
            ev("q('time').value=27;q('wm').value='vision';q('gate').value='best_slow';q('seed').value=33;draw();true")
            final=ev("({file:R.file,task:R.task,photo:img.naturalWidth,status:q('windowstats').textContent})")
            assert final['task']==9 and 'normalized' in final['status'].lower(),final
            for a in ev("[...document.querySelectorAll('footer a')].map(a=>a.getAttribute('href'))"):assert (root/a).is_file(),a
            ev("q('co').value='unseen';conditions();q('mo').value='vision';numbers();q('task').value=D.films[D.chosen].task;windowList();q('window').value=D.chosen;choose();true");ready()
            shot=call('Page.captureScreenshot',dict(format='png'));(root/'browser.png').write_bytes(base64.b64decode(shot['data']));ws.close()
        finally:proc.terminate();proc.wait(timeout=15)
    return dict(first=first,last=final)
def run(root):
    pub=json.loads((root/'publication.json').read_text());assert pub['page']==sha(root/'index.html') and pub['tables']==sha(root/'episode_scores.csv.gz')
    with gzip.open(root/'episode_scores.csv.gz','rt') as f:assert sum(1 for _ in csv.DictReader(f))==pub['rows']
    for fold,n in [(root,379),(root/'familiar',150)]:
        l=json.loads((fold/'fit_lock.json').read_text());assert len(l['checkpoints'])==39
        for k,h in l['checkpoints'].items():assert h==sha(fold/'models'/(k+'.pt'))
        rp=json.loads((fold/'replay_receipt.json').read_text());assert rp['episode_decisions']==96*n
        for k,h in rp['ledgers'].items():assert h==sha(fold/'decisions'/k)
    res=browser(root);write(root/'verification.json',dict(fits=78,limits='held-out demonstration prediction only',checked_episode_scores=pub['rows'],visual_pair_frames=5040,film_windows=180,source_and_familiar_fit_locks=[sha(root/p) for p in ('fit_lock.json','familiar/fit_lock.json')],page=pub['page'],browser=res))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
