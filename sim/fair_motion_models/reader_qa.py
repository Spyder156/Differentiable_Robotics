"""Exercise locally archived films and embed controls in a real standalone browser."""
import base64
import json
from pathlib import Path
import subprocess
import tempfile
import time
import urllib.request

import websocket

from mirror import BASE, write


def run():
    reader=BASE/'reader';page=reader/'index.html';rows=[]
    with tempfile.TemporaryDirectory(prefix='browser-qa-',dir=BASE) as working:
        with subprocess.Popen(['/usr/bin/google-chrome','--headless','--disable-gpu','--disable-background-networking','--disable-sync','--no-first-run','--no-default-browser-check',f'--user-data-dir={working}','--window-size=1440,900','--remote-debugging-port=0','--remote-allow-origins=*',page.as_uri()],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL) as child:
            try:
                for _ in range(100):
                    portfile=Path(working)/'DevToolsActivePort'
                    if portfile.exists():break
                    time.sleep(.1)
                port=portfile.read_text().splitlines()[0];tabs=json.load(urllib.request.urlopen(f'http://localhost:{port}/json/list'));tab=next(t for t in tabs if t['url']==page.as_uri());ws=websocket.create_connection(tab['webSocketDebuggerUrl'],timeout=12)
                counter=0
                def call(method,params):
                    nonlocal counter
                    counter+=1;msg=counter;ws.send(json.dumps(dict(id=msg,method=method,params=params)))
                    while True:
                        response=json.loads(ws.recv())
                        if response.get('id')==msg:
                            assert 'error' not in response,response
                            return response['result']
                def evaluate(code):
                    r=call('Runtime.evaluate',dict(expression=code,returnByValue=True,awaitPromise=True));assert 'exceptionDetails' not in r,r;return r['result'].get('value')
                def shot(name):write(reader/name,base64.b64decode(call('Page.captureScreenshot',dict(format='png'))['data']))
                check="[...document.querySelectorAll('#contact-example img')].length===2 && [...document.querySelectorAll('#contact-example img')].every(i=>i.complete&&i.naturalWidth===256)"
                for _ in range(100):
                    if evaluate(check):break
                    time.sleep(.05)
                assert evaluate(check)
                for value in (0,9,25):
                    r=evaluate("(()=>{const x=document.querySelector('#contact-example input'); x.value="+str(value)+";x.dispatchEvent(new Event('input'));return {tick:document.querySelector('#contact-example output').textContent,urls:[...document.querySelectorAll('#contact-example img')].map(x=>x.getAttribute('src'))}})()")
                    rows.append(r)
                assert len({r['tick'] for r in rows})==3
                evaluate("document.querySelector('#contact-example').scrollIntoView({block:'center'})");time.sleep(.2);shot('contact_browser.png')
                example=bool(evaluate('window.FAIR_MOTION_EXAMPLES != null'))
                if example:
                    before=evaluate("document.getElementById('tick').value");evaluate("document.getElementById('next').click()");assert before!=evaluate("document.getElementById('tick').value")
                    evaluate("document.getElementById('stage').selectedIndex=1;document.getElementById('stage').dispatchEvent(new Event('change'));document.getElementById('trajectory').scrollIntoView({block:'center'})");time.sleep(.25);shot('episode_browser.png')
                optical = evaluate("Boolean(window.OPTICAL_CASE)")
                if optical:
                    assert evaluate("document.querySelectorAll('#optical-replay select').length") == 2
                    optical_controls = evaluate("""(async()=>{
                      const c=document.querySelector('#optical-replay'),s=c.querySelector('input'),camera=c.querySelector('select');
                      const frames=[];
                      for(const j of [0,4,5]){
                        s.value=j;s.dispatchEvent(new Event('input'));
                        await c.querySelector('img').decode();
                        frames.push([c.querySelector('img').getAttribute('src'),c.querySelector('h3').textContent]);
                      }
                      camera.value='wrist';camera.dispatchEvent(new Event('change'));
                      await c.querySelector('img').decode();frames.push([c.querySelector('img').getAttribute('src'),c.querySelector('h3').textContent]);
                      return frames;
                    })()""")
                    assert len({pair[0] for pair in optical_controls})==4
                    evaluate("document.querySelector('#optical-replay').scrollIntoView({block:'center'})");time.sleep(.25);shot('optical_browser.png')
                else:
                    optical_controls=[]
                if evaluate("Boolean(window.FAIR_MOTION_REPORT.literal_cross)"):
                    assert evaluate("""(()=>{
                        const contents=document.getElementById('placement');
                        const table=[...contents.querySelectorAll('table')].find(t=>t.textContent.includes('Motor receiving the cuts'));
                        return table?.rows.length===4 && table.rows[1].textContent.includes('10/10') &&
                               !!contents.querySelector('a[href="../demonstrations/literal_cross/summary.json"]');
                    })()""")
                status=dict(optical_scrub=optical_controls,local_url=page.as_uri(),browser_product=call('Browser.getVersion',{})['product'],contact_scrub=rows,embedding_exercised=example,training_table_rows=evaluate("document.querySelectorAll('#results tr').length"));write(reader/'browser_verified.json',(json.dumps(status,indent=2)+'\n').encode());ws.close()
            finally:
                child.terminate();child.wait(timeout=10)


if __name__=='__main__':run()
