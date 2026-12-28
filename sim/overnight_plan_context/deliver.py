"""Verify native bytes on the HDD and open a fresh extraction of the offline films."""
import argparse,base64,json,subprocess,tempfile,time,urllib.parse,urllib.request,zipfile
from pathlib import Path
import websocket
from plan_register import save,sha
from present import render

def inspect(folder):
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        page=(folder/'report/index.html').as_uri()
        proc=subprocess.Popen(['google-chrome','--headless=new','--no-sandbox','--disable-background-networking','--disable-gpu','--no-first-run','--remote-allow-origins=*','--remote-debugging-port=0','--window-size=1420,960','--user-data-dir='+tmp,page],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            port=Path(tmp)/'DevToolsActivePort'
            for _ in range(100):
                if port.exists():break
                time.sleep(.1)
            tabs=json.load(urllib.request.urlopen('http://127.0.0.1:'+port.read_text().splitlines()[0]+'/json/list'))
            ws=websocket.create_connection(next(t['webSocketDebuggerUrl'] for t in tabs if t['url']==page),suppress_origin=True,timeout=10)
            seq=0
            def command(method,params):
                nonlocal seq
                seq+=1;ws.send(json.dumps(dict(id=seq,method=method,params=params)))
                while True:
                    r=json.loads(ws.recv())
                    if r.get('id')==seq:return r['result']
            def js(s):
                r=command('Runtime.evaluate',dict(expression=s,returnByValue=True,awaitPromise=True))
                assert 'exceptionDetails' not in r,r
                return r['result'].get('value')
            for _ in range(100):
                if js("document.readyState==='complete' && document.querySelectorAll('#films img').length===6"):break
                time.sleep(.1)
            data=[]
            for scene in ('object','10'):
                js("e('scene').value="+json.dumps(scene)+";e('scene').dispatchEvent(new Event('change'));e('time').value=16;e('time').dispatchEvent(new Event('input'));")
                for _ in range(50):
                    if js("[...document.images].every(x=>x.complete&&x.naturalWidth)"):break
                    time.sleep(.1)
                r=js("({n:document.images.length,loaded:[...document.images].every(x=>x.naturalWidth>0),goal:e('goal').textContent,decision:e('decision').textContent,urls:[...document.links].map(x=>x.href),tick:e('tick').textContent})")
                assert r['n']==6 and r['loaded'] and r['tick']=='16' and 'angle' in r['decision'],r
                for url in r['urls']:assert Path(urllib.request.url2pathname(urllib.parse.urlparse(url).path)).exists(),url
                data.append({k:r[k] for k in ('goal','tick','decision')})
            screencap=command('Page.captureScreenshot',{'format':'png'})
            (folder/'report/preview.png').write_bytes(base64.b64decode(screencap['data']));ws.close()
            return data
        finally:proc.terminate();proc.wait(timeout=15)

def verify(root):
    receipt=json.loads((root/'verified.json').read_text());actual=json.loads((root/'native_digests.json').read_text())
    assert sha(root/'protocol.json')==receipt['protocol'] and sha(root/'native_digests.json')==receipt['native_manifest']
    assert sha(root/'summary.json')==receipt['summary'] and sha(root/'case_matrix.json')==receipt['matrix']
    for key,digest in receipt['code'].items():assert sha(root/key)==digest,key
    for name,digest in receipt['frozen'].items():assert sha(root/'models'/name)==digest,name
    for f,digest in actual.items():assert sha(root/f)==digest,f
    assert len(actual)==receipt['total_native']==4080
    render(root);inspect(root)
    datafiles=('protocol.json','summary.json','case_matrix.json','verified.json','native_digests.json','source_mechanism.json','directional_mechanism.json','event_anticipation/results.json','event_anticipation/protocol.json','source/routing_gradients.json','source/plan_swap_protocol.json','source/live_parity.json')
    files=[root/n for n in datafiles]+list(sorted((root/'report').rglob('*')))
    dest=root/'plan-context-reader.zip';tmp=dest.with_suffix('.part')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as pack:
        for f in files:
            if f.is_file():pack.write(f,'plan-context/'+str(f.relative_to(root)))
    tmp.replace(dest)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        with zipfile.ZipFile(dest) as z:z.extractall(temp)
        folder=Path(temp)/'plan-context'
        for f in files:
            if f.is_file():assert sha(folder/f.relative_to(root))==sha(f)
        ui=inspect(folder)
    save(root/'delivery.json',dict(physical_files=len(actual),native_bytes=sum((root/f).stat().st_size for f in actual),weights=len(receipt['frozen']),code_hashes=True,
         zip_sha=sha(dest),zip_bytes=dest.stat().st_size,browser_scenes=ui,clean_extraction=True))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);verify(p.parse_args().root)

