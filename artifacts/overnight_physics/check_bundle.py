"""Extract the final research packet on the HDD and validate it in a disconnected browser.

Run with the local environment that includes Pillow and websocket-client:
  /home/raghav/miniconda3/bin/python artifacts/overnight_physics/check_bundle.py /path/to/robot-timing-study.zip
The adjacent bundle_qa directory retains the source ZIP digest, full receipt and screenshots.
"""
import argparse
import base64
from collections import deque
from contextlib import contextmanager
from functools import partial
import hashlib
from html.parser import HTMLParser
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
from threading import Thread
import time
from urllib.parse import unquote,urlsplit
import urllib.request
from zipfile import ZipFile
from PIL import Image
import websocket

FIGURES=('architecture','mixer-trace','camera-motion','solver-geometry','optical-sampling','observed-attention','timing-failures','fixed-cutter-original','fixed-cutter-fresh')

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(path,data):
    tmp=path.with_suffix('.part');tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(path)

class References(HTMLParser):
    def __init__(self):super().__init__();self.refs=[];self.anchors=set()
    def handle_starttag(self,tag,attributes):
        attrs=dict(attributes)
        if ident:=attrs.get('id'):self.anchors.add(ident)
        for k in ('href','src','poster'):
            v=attrs.get(k)
            if v and not v.startswith(('data:','blob:','javascript:','mailto:')):self.refs.append((tag,k,v))

def resolve(root,page,ref):
    u=urlsplit(ref)
    if u.scheme or u.netloc:
        if u.scheme in ('http','https'):return None
        raise ValueError(f'Nonportable file reference {ref} in {page.relative_to(root)}')
    path=(page.parent/unquote(u.path)).resolve() if u.path else page
    if not path.is_relative_to(root):raise ValueError(f'Link escapes extracted ZIP {ref} in {page.relative_to(root)}')
    if path.is_dir():path=path/'index.html'
    assert path.is_file(),(str(page.relative_to(root)),ref)
    return path

def extract(zipped,root):
    with ZipFile(zipped) as z:
        names=z.namelist();assert len(names)==len(set(names))
        for member in z.infolist():
            p=Path(member.filename)
            assert not p.is_absolute() and '..' not in p.parts and not stat.S_ISLNK(member.external_attr>>16),member.filename
        assert z.testzip() is None
        z.extractall(root)
    return len(names)

def static_checks(root):
    pages=sorted(root.rglob('*.html'));external=[];links=0
    for page in pages:
        parser=References();parser.feed(page.read_text())
        for tag,kind,ref in parser.refs:
            if ref.startswith('#'):
                # Some nested pages attach anchors at runtime; navigate those dynamically below.
                continue
            p=resolve(root,page,ref)
            if p is None:
                external.append(dict(page=str(page.relative_to(root)),url=ref))
                assert tag=='a' and kind=='href',(page,tag,ref)
            else:links+=1
    figures={}
    for stem in FIGURES:
        p=root/(stem+'.png');doc=root/(stem+'.pdf')
        with Image.open(p) as image:
            image.load();small=image.convert('RGB').resize((80,60));colors=len(set(small.getdata()))
            assert image.width>=300 and image.height>=160 and colors>=24,(p.name,image.size,colors)
            figures[stem]=dict(dimensions=list(image.size),sampled_colors=colors,pdf_bytes=doc.stat().st_size)
        with doc.open('rb') as f:assert f.read(5)==b'%PDF-'
    return dict(html_files=[str(p.relative_to(root)) for p in pages],local_html_references=links,external_navigation_only=external,figures=figures)

class LocalHandler(SimpleHTTPRequestHandler):
    def log_message(self,*args):pass
    def end_headers(self):
        self.send_header('Cache-Control','no-store');super().end_headers()

class Chrome:
    def __init__(self,ws):self.ws=ws;self.seq=0;self.errors=[];self.requests=set();self.http_failures=[]
    def command(self,method,params=None):
        self.seq+=1;seq=self.seq;self.ws.send(json.dumps(dict(id=seq,method=method,params=params or {})))
        while True:
            msg=json.loads(self.ws.recv());event=msg.get('method','')
            if event=='Runtime.exceptionThrown':self.errors.append(msg['params']['exceptionDetails'].get('exception',{}).get('description',str(msg['params'])))
            if event=='Network.requestWillBeSent':self.requests.add(msg['params']['request']['url'])
            if event=='Network.responseReceived':
                response=msg['params']['response']
                if response['status']>=400 and not response['url'].endswith('/favicon.ico'):self.http_failures.append((response['status'],response['url']))
            if msg.get('id')==seq:
                if 'error' in msg:raise RuntimeError(msg['error'])
                return msg['result']
    def evaluate(self,js):
        res=self.command('Runtime.evaluate',dict(expression=js,returnByValue=True,awaitPromise=True))
        if 'exceptionDetails' in res:raise ValueError(res['exceptionDetails'].get('exception',{}).get('description',str(res)))
        return res['result'].get('value')
    def go(self,url):
        reply=self.command('Page.navigate',dict(url=url))
        assert not reply.get('errorText'),reply
        for _ in range(300):
            if self.evaluate('location.href==='+json.dumps(url)+"&&document.readyState==='complete'"):return
            time.sleep(.07)
        raise TimeoutError(url)
    def screenshot(self,path):
        v=self.command('Page.captureScreenshot',dict(format='png',fromSurface=True));path.write_bytes(base64.b64decode(v['data']))

@contextmanager
def browser(profile):
    executable=shutil.which('google-chrome-stable') or shutil.which('chromium') or shutil.which('chromium-browser')
    assert executable,'Chromium required'
    process=subprocess.Popen([executable,'--headless=new','--disable-gpu','--disable-background-networking','--no-first-run','--remote-debugging-address=127.0.0.1','--remote-debugging-port=0','--window-size=1440,1080','--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1, EXCLUDE localhost','--user-data-dir='+str(profile),'about:blank'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        fp=profile/'DevToolsActivePort'
        for _ in range(200):
            if fp.exists():break
            time.sleep(.08)
        port=fp.read_text().splitlines()[0];tabs=json.load(urllib.request.urlopen('http://127.0.0.1:'+port+'/json/list'))
        sock=websocket.create_connection(next(t['webSocketDebuggerUrl'] for t in tabs if t['type']=='page'),timeout=120,suppress_origin=True)
        c=Chrome(sock);c.command('Page.enable');c.command('Runtime.enable');c.command('Network.enable')
        yield c
        sock.close()
    finally:
        process.terminate();process.wait(timeout=15)

# Real photographs must occupy the full canvas with varied, opaque sensor pixels. This rejects
# empty canvases, a colored background, and the simple few-color plots used elsewhere in the reader.
PIXELS="""function photo(canvas){const g=canvas.getContext('2d').getImageData(0,0,canvas.width,canvas.height).data;
 let colors=new Set,lo=255,hi=0,colored=0,opaque=0,hash=2166136261;
 for(let j=0;j<g.length;j+=16){const [r,v,b,a]=g.subarray(j,j+4);if(a<250)continue;opaque++;colors.add((r>>3)*1024+(v>>3)*32+(b>>3));lo=Math.min(lo,r,v,b);hi=Math.max(hi,r,v,b);if(Math.max(r,v,b)-Math.min(r,v,b)>6)colored++;hash=Math.imul(hash^r,16777619);hash=Math.imul(hash^v,16777619);hash=Math.imul(hash^b,16777619);}
 if(opaque<g.length/18||colors.size<10||hi-lo<25||colored<12)throw Error('Empty or flat camera '+[canvas.width,canvas.height,opaque,colors.size,hi-lo,colored]);return hash>>>0;}"""

def siblings(c,url,qa):
    c.go(url)
    code="""(async()=>{"""+PIXELS+"""
     let counts={},cells=0,swaps=0,changed=0,views=0;const uniquePairs=new Set;
     for(const panel of ['fresh','original']){
       $('cohort').value=panel;$('cohort').dispatchEvent(new Event('change'));counts[panel]=$('pick').options.length;
       if(counts[panel]!==({fresh:12,original:16})[panel])throw Error('bad eligible physical pairs');
       for(let i=0;i<counts[panel];i++){
         $('pick').value=i;$('pick').dispatchEvent(new Event('change'));uniquePairs.add(pair.nominal+'/'+pair.perturbed);
         if(data[0].ticks.length!==20||JSON.stringify(data[0].ticks)!==JSON.stringify(data[1].ticks)||JSON.stringify(data[0].commands)!==JSON.stringify(data[1].commands))throw Error('command/time pair drift');
         if((data[0].goal.decision-data[0].goal.carry)*(data[1].goal.decision-data[1].goal.carry)!==-1)throw Error('identical goal preferences');
         let signatures=[];
         for(const camera of ['rgb','wrist']){
           $('view').value=camera;$('view').dispatchEvent(new Event('change'));await Promise.all(sprites.map(im=>im.decode()));let sig=[];
           for(const frame of [0,9,19]){$('moment').value=frame;$('moment').dispatchEvent(new Event('input'));sig.push(photo($('cam0')),photo($('cam1')));cells+=2;}
           signatures.push(sig.join());views++;
         }
         if(signatures[0]===signatures[1])throw Error('wrist duplicates exterior');
         const tables=new Set();
         for(const model of ['adapted_turn','adapted_direct','fixed_angle','fixed_signed']){
           $('model').value=model;$('model').dispatchEvent(new Event('change'));
           const trs=Array.from($('result').rows);if(trs.length!==6)throw Error('swap count');
           const keys=Object.keys(rules);for(let j=0;j<6;j++){let v=data[1].outputs[model][keys[j]],action=v>0?'decision':'carry',shown=Array.from(trs[j].cells).map(c=>c.textContent);if(!Number.isFinite(v)||Math.abs(+shown[1]-v)>.000501||shown[2]!== (v>0?'Retry':'Carry')||shown[3]!== (data[1].goal[action]?'Solved':'Missed'))throw Error('wrong numerical swap');swaps++;}
           tables.add($('result').innerText);
         }
         changed+=tables.size>1?1:0;
       }
     }
     return {counts,unique_pairs:uniquePairs.size,distinct_view_selections:views,actual_canvas_checks:cells,verified_sensor_swap_rows:swaps,cases_with_table_changes:changed};
    })()"""
    result=c.evaluate(code)
    assert (result['unique_pairs'],result['actual_canvas_checks'],result['verified_sensor_swap_rows'],result['cases_with_table_changes'])==(28,336,672,28)
    c.evaluate("$('cohort').value='fresh';panel();$('view').value='wrist';load();Promise.all(sprites.map(im=>im.decode())).then(()=>{show();return true})")
    c.screenshot(qa/'same-motion.png');return result

def center(c,url,root,qa):
    c.go(url)
    result=c.evaluate("""(async()=>{"""+PIXELS+"""
      let frames=0;const seen=new Set;for(let i=0;i<clips.length;i++){$('clip').value=i;$('clip').dispatchEvent(new Event('change'));
       await Promise.all(ctxs.flatMap(x=>[x.p.camera,x.p.wrist].filter(Boolean).map(s=>getImg(s.url).decode())));
       for(const t of [0,Math.floor(+$('tick').max/2),+$('tick').max]){$('tick').value=t;draw();for(const x of ctxs){if(x.p.camera){photo(x.cam);seen.add(x.p.camera.url);frames++;}if(x.p.wrist){photo(x.wrist);seen.add(x.p.wrist.url);frames++;}}}
      }
      const figures=[];for(const img of document.images){await img.decode();if(!img.naturalWidth)throw Error('empty figure');figures.push(img.getAttribute('src'));}
      const linked=[...document.querySelectorAll('a[href]')].map(a=>a.getAttribute('href'));
      for(const href of linked){if(href.startsWith('#')&&!document.getElementById(href.slice(1)))throw Error('Missing section: '+href);}
      return {cards:DATA.parts.length,rendered_clip_count:clips.length,camera_canvas_checks:frames,unique_camera_assets:seen.size,figures,linked};
    })()""")
    linked=set(result.pop('linked'));actual=set()
    for href in linked:
        target=resolve(root,root/'index.html',href)
        if target:
            actual.add(str(target.relative_to(root)))
            if target.suffix=='.json':json.loads(target.read_text())
    assert 'same-motion.html' in actual,'The central packaged page lacks a reachable same-motion reader'
    assert result['rendered_clip_count']>0 and result['camera_canvas_checks']>=12
    c.evaluate("document.querySelector('#design').scrollIntoView();true");c.screenshot(qa/'central-architecture.png')
    result['reachable_files']=sorted(actual);return result

def nested(c,server,root,starting):
    queue=deque(sorted(set(v for v in starting if v.endswith('.html'))));seen=set();stats={}
    while queue:
        name=queue.popleft()
        if name in seen:continue
        seen.add(name);page=root/name;c.go(server+name)
        doc=c.evaluate("""(async()=>{let img=[];for(const im of document.images){if(im.loading==='lazy')im.loading='eager';if(!im.getAttribute('src'))continue;await im.decode();img.push([im.naturalWidth,im.naturalHeight]);}
        return {title:document.title,text:document.body.innerText.length,hrefs:[...document.querySelectorAll('a[href]')].map(i=>i.getAttribute('href')),img:img.length,canvas:document.querySelectorAll('canvas').length};})()""")
        assert doc['text']>35,(name,doc)
        resolved=[]
        for ref in doc.pop('hrefs'):
            target=resolve(root,page,ref)
            if target:
                entry=str(target.relative_to(root));resolved.append(entry)
                if entry.endswith('.html') and entry not in seen:queue.append(entry)
        doc['resolved_links']=len(resolved);stats[name]=doc
    return stats


def cold_transfer(c,url,qa):
    c.go(url)
    result=c.evaluate("""(async()=>{"""+PIXELS+"""
      await Promise.all(pictures.map(im=>im.decode()));const early=photo(panes[1][0]);
      document.getElementById('jump').click();const tick=+document.getElementById('tick').value;
      const m=data.pair[1],n=data.pair[0],first=m.held.findIndex(objects=>objects.includes('milk_1'));
      if(tick!==first||tick<1||m.held.slice(0,tick).some(objects=>objects.includes('milk_1'))||!m.held[tick].includes('milk_1')||m.target.includes('milk_1'))throw Error('Milk is not the first wrong held lift');
      if(!/tomato sauce/i.test(data.trial)||!m.target.some(o=>o.includes('tomato_sauce'))||n.success!==true||m.success!==false)throw Error('Unexpected instruction transfer demonstration');
      if(JSON.stringify(n.start)!==JSON.stringify(m.start)||!panes[1][1].textContent.includes('milk')||!panes[1][1].classList.contains('bad'))throw Error('Held-out wrong object not shown');
      if(!document.querySelectorAll('#pair h3')[1].textContent.includes('withheld'))throw Error('The held-out film is not the labeled film');
      const frame=m.ticks.filter(v=>v<=tick).at(-1);if(!panes[1][2].textContent.includes('Image t='+frame+' '))throw Error('Displayed camera tick disagrees');
      const now=photo(panes[1][0]);photo(panes[0][0]);if(now===early)throw Error('Camera did not move after jump');
      for(const o of Array.from(document.getElementById('arm').options)){document.getElementById('arm').value=o.value;document.getElementById('arm').dispatchEvent(new Event('change'));if(document.querySelectorAll('#table tr').length<6)throw Error('Missing transfer table');}
      return {native_wrong_object:'milk_1',instructed_target:m.target,policy:'withheld',jump_tick:tick,native_camera_tick:frame,training_seeds:data.seeds,files:data.pair.map(p=>({archive:p.archive,sha256:p.sha256})),headings:[...document.querySelectorAll('#pair h3')].map(x=>x.textContent),documented_control_budget:[n.launches.length,m.launches.length]};
    })()""")
    c.screenshot(qa/'cold-wrong-object.png');return result

def prospective_recovery(c,url,n):
    """Check the selected camera, decision, chosen branch and terminal result on every case."""
    c.go(url)
    result=c.evaluate("""(async()=>{"""+PIXELS+"""
        let cells=0,choices=0,views=0;const ids=new Set;
        for(let i=0;i<d.rows.length;i++){
          const row=d.rows[i];ids.add(row.id);q('case').value=i;q('case').dispatchEvent(new Event('change'));
          let signatures=[];
          for(const camera of ['rgb','wrist']){
            q('camera').value=camera;q('camera').dispatchEvent(new Event('change'));
            await Promise.all(clips.map(x=>x.im.decode()));q('jump').click();
            if(+q('time').value!==row.decision)throw Error('wrong decision tick');
            draw();const sig=clips.map(x=>photo(x.cv));cells+=2;
            q('time').value=q('time').max;q('time').dispatchEvent(new Event('input'));
            for(const x of clips){sig.push(photo(x.cv));cells++;
              if(!x.sub.textContent.includes(x.m.goal?'Full goal achieved':'Timed out'))throw Error('wrong displayed terminal result');}
            signatures.push(sig.join());views++;
          }
          if(signatures[0]===signatures[1])throw Error('duplicate views');
          for(const name of [d.result.primary,d.result.direct]){
            q('model').value=name;q('model').dispatchEvent(new Event('change'));
            if(!clips[Number(row.choices[name])].a.classList.contains('chosen')||document.querySelectorAll('#movies .chosen').length!==1)throw Error('wrong chosen branch');
            choices++;
          }
        }
        return {unique_cases:ids.size,camera_views:views,colored_canvas_cells:cells,model_selections:choices};
     })()""")
    assert (result['unique_cases'],result['camera_views'],result['colored_canvas_cells'],result['model_selections'])==(n,2*n,8*n,2*n)
    return result

def timing_trees(c,url):
    c.go(url)
    return c.evaluate("""(async()=>{"""+PIXELS+"""
       const ids=new Set,modes=new Set,examples={},counts={cases:0,views:0,branch_camera_cells:0,model_choices:0};
       for(const [i,r] of d.rows.entries()){
         ids.add(r.id);modes.add(r.mode);counts.cases++;
         $('case').value=i;$('case').dispatchEvent(new Event('change'));
         if($('words').textContent!==r.instruction||r.t_early>=r.t_late)throw Error('Instruction or temporal ordering drift');
         const signatures=[];
         for(const camera of ['rgb','wrist']){
           $('view').value=camera;$('view').dispatchEvent(new Event('change'));
           await Promise.all(cards.map(x=>x.im.decode()));
           if(cards.map(x=>x.k).join()!=='carry,early_retry,late_retry')throw Error('Expected all three physical actions');
           const sig=[];
           for(const key of ['early','late','terminal']){
             if(key==='terminal'){$('time').value=$('time').max;$('time').dispatchEvent(new Event('input'))}
             else{$(key).click();if(+$('time').value!==r['t_'+key])throw Error('Incorrect decision jump')}
             if($('tick').textContent!=='Control tick '+$('time').value)throw Error('Wrong displayed control tick');
             for(const x of cards){sig.push(photo(x.cv));counts.branch_camera_cells++;
               if(key==='terminal'&&!x.note.textContent.includes(x.m.goal?'Goal complete':'Timeout'))throw Error('Wrong final native goal');}
           }
           signatures.push(sig.join());counts.views++;
         }
         if(signatures[0]===signatures[1])throw Error('Wrist duplicates exterior');
         for(const key of ['angle_true','direct_true']){
           $('model').value=key;$('model').dispatchEvent(new Event('change'));
           const issued=r.choices[key],expected=r.early_utilities[key]>0?'early_retry':r.late_utilities[key]>0?'late_retry':'carry';
           if(issued!==expected||!cards.find(x=>x.k===issued).box.classList.contains('chosen')||document.querySelectorAll('#grid .chosen').length!==1||
              !$('utility').textContent.includes(branches[issued])||!$('utility').textContent.includes('at tick '+r.t_early+':')||
              !$('utility').textContent.includes('at tick '+r.t_late+':'))throw Error('Wrong model action or score time');
           counts.model_choices++;
         }
         if(!(r.mode in examples))examples[r.mode]={id:r.id,early:r.t_early,late:r.t_late,geometry:r.choices.angle_true,direct:r.choices.direct_true};
       }
       if(ids.size!==counts.cases||![54,90].includes(ids.size))throw Error('Missing registered case');
       if(ids.size===90&&(!modes.has('slick')||!modes.has('slip')))throw Error('Missing late perturbation siblings');
       return {...counts,modes:[...modes],examples};
    })()""")

def morning_brief(c,endpoint,root,archive):
    c.go(endpoint+'morning-brief.html')
    result=c.evaluate("""(async()=>{"""+PIXELS+"""
      const target='studies/encoder_ablation/recovery_surprise/reader/index.html';
      const links=[...document.querySelectorAll('a')].filter(a=>a.getAttribute('href')===target);
      if(!links.length)throw Error('Missing link to combined timing cases');
      const img=document.querySelector('img[src$="recovery_surprise/input_figures/wrist.png"]');
      if(!img)throw Error('Missing physical wrist picture');
      await img.decode();const cv=document.createElement('canvas');cv.width=img.naturalWidth;cv.height=img.naturalHeight;
      cv.getContext('2d').drawImage(img,0,0);const pixel_signature=photo(cv);
      return {portable_links:links.length,linked_page:target,photo:img.getAttribute('src'),width:cv.width,height:cv.height,pixel_signature};
    })()""")
    image=root/result['photo']
    result['photo_sha256']=sha(image)
    current=archive.parent/result['photo'].removeprefix('studies/')
    if current.exists():assert sha(current)==result['photo_sha256']
    return result

def terminal_diagnosis(root,archive):
    import numpy as np
    report=root/'results/encoder_ablation/recovery_surprise/failure_stages.json'
    data=json.loads(report.read_text());counts=data['counts']
    assert data['starts']==90 and data['no_successful_timing']==len(data['cases'])==40
    expected={'No finger contact':4,'Contact without grasp':10,'Grasp without held lift':7,'Held lift, goal unfinished':19}
    assert counts==expected
    names=list(expected);base=archive.parent/'encoder_ablation'
    result=dict(starts=90,all_timing_failures=40,counts=counts)
    if not base.is_dir():return result
    actual={};paths={}
    for folder in ('recovery_timing','recovery_surprise'):
        for name,digest in json.loads((base/folder/'verified_native_digests.json').read_text()).items():
            p=(base if folder=='recovery_timing' else base/folder)/name;paths[p]=digest
    for row in data['cases']:
        parts=[p for p in paths if p.name.startswith(row['id']+'_')];assert len(parts)==3
        stages=[]
        for p in parts:
            assert sha(p)==paths[p]
            with np.load(p) as z:
                assert not bool(z['goal'])
                j=int(z['truth_target']);grasp=z['truth_grasp'][:,j];height=z['truth_positions'][:,j,2]-z['truth_z0'][j]
                stages.append(3 if np.any(grasp & (height>=.025)) else 2 if grasp.any() else 1 if z['truth_touch'][:,j].any() else 0)
        assert names[max(stages)]==row['stage']
        actual[row['id']]=names[max(stages)]
    photos=[]
    with Image.open(root/'timing-failures.png') as native_figure:
        fig=native_figure.convert('RGB');w,h=fig.size
        for side,stage in enumerate((names[1],names[3])):
            row=min((r for r in data['cases'] if r['stage']==stage),key=lambda r:hashlib.sha256(r['id'].encode()).digest())
            with np.load(base/row['file']) as z:
                ts=z['frames'];rgb=z['rgb']
                for col,idx in enumerate([int(np.abs(ts-row['tick']).argmin()),len(ts)-1]):
                    side_px=.195*h;cx=w*(.055+.48*side+.218*col+.194/2);cy=h*(1-.16-.195/2)
                    bounds=tuple(round(v) for v in (cx-side_px/2,cy-side_px/2,cx+side_px/2,cy+side_px/2))
                    actual_pixels=np.asarray(fig.crop(bounds).resize((32,32),Image.Resampling.BOX),dtype=float)
                    expected_pixels=np.asarray(Image.fromarray(rgb[idx]).resize((32,32),Image.Resampling.BOX),dtype=float)
                    mae=float(np.abs(actual_pixels-expected_pixels).mean());assert mae<5,(row['id'],idx,mae)
                    photos.append(dict(id=row['id'],tick=int(ts[idx]),pixel_mae_0_255=mae,photo_region=bounds))
    return {**result,'source_native_paths_verified':3*len(actual),'native_photographs':photos}

def freshness(archive,root,transfer):
    source=archive.parent/'reader'
    if not source.is_dir():return {'available':False}
    names=['instruction-transfer.html','same-motion.html']+[stem+ext for stem in FIGURES for ext in ('.png','.pdf')]
    matches={}
    for name in names:
        original=source/name;packaged=root/name
        matches[name]=sha(packaged)
        assert matches[name]==sha(original),('Stale standalone asset',name)
    native=archive.parent/'short_holdout'
    if native.is_dir():
        import numpy as np
        for i,item in enumerate(transfer['files']):
            paths=[p for p in native.rglob(item['archive']) if sha(p)==item['sha256']]
            assert paths,('Documented native source missing',item['archive'])
            if i==1:
                with np.load(paths[0]) as row:
                    obj=list(row['objects']).index('milk_1')
                    hits=np.flatnonzero(row['grasp'][:,obj] & (row['rise'][:,obj]>=.025))
                    assert len(hits) and int(hits[0])==transfer['jump_tick']
    return dict(available=True,asset_sha256=matches,native_heldout_milk_trace_verified=native.is_dir())

def run(archive,qa):
    archive=archive.resolve();qa.mkdir(exist_ok=True,parents=True)
    source_sha=sha(archive);start=time.time()
    with tempfile.TemporaryDirectory(dir=qa,prefix='extracted-') as tree,tempfile.TemporaryDirectory(dir='/dev/shm',prefix='offline-bundle-chrome-') as profile:
        root=Path(tree).resolve();size=extract(archive,root);st=static_checks(root)
        # Default Chrome file:// use is tested directly. A localhost-only origin also permits PNG
        # canvas readback for the main page's external sibling JPEG assets without relaxing file security.
        http=ThreadingHTTPServer(('127.0.0.1',0),partial(LocalHandler,directory=str(root)));thread=Thread(target=http.serve_forever,daemon=True);thread.start()
        endpoint='http://127.0.0.1:'+str(http.server_port)+'/'
        try:
            with browser(Path(profile)) as c:
                c.go((root/'index.html').as_uri())
                assert c.evaluate("typeof DATA==='object'&&document.querySelectorAll('#parts a').length>0"),'Central file:// direct-open failed'
                sb=siblings(c,(root/'same-motion.html').as_uri(),qa)
                transfer=cold_transfer(c,(root/'instruction-transfer.html').as_uri(),qa);current=freshness(archive,root,transfer);terminal=terminal_diagnosis(root,archive)
                central=center(c,endpoint+'index.html',root,qa);children=nested(c,endpoint,root,central['reachable_files'])
                if (root/'studies/encoder_ablation/recovery_surprise/reader/index.html').exists():
                    assert 'morning-brief.html' in children
                    morning=morning_brief(c,endpoint,root,archive)
                else:morning=None
                assert 'instruction-transfer.html' in children,'Cold instruction-transfer reader is unreachable'
                prospective={}
                timing={}
                for name,doc in children.items():
                    if doc['title']=='One policy, two opportunities, three real futures':
                        timing[name]=timing_trees(c,endpoint+name)
                for tag,count in (('third',45),('early',54)):
                    name='studies/encoder_ablation/recovery_'+tag+'/reader/index.html'
                    if (root/name).is_file():
                        assert name in children,('Unreachable prospective reader',name)
                        prospective[tag]=prospective_recovery(c,endpoint+name,count)
                orphans=sorted(set(st['html_files'])-set(children));extra=nested(c,endpoint,root,orphans) if orphans else {}
                off=[u for u in c.requests if u.startswith(('http:','https:')) and not u.startswith(endpoint)]
                assert not c.errors,c.errors[:8];assert not off,off[:8];assert not c.http_failures,c.http_failures[:8]
        finally:http.shutdown();http.server_close();thread.join(timeout=5)
    assert sha(archive)==source_sha,'ZIP changed during inspection'
    receipt=dict(zip=str(archive),zip_sha256=source_sha,zip_bytes=archive.stat().st_size,zip_members=size,inspection_started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime(start)),
                 duration_seconds=round(time.time()-start,2),static=st,central=central,same_motion=sb,cold_instruction_transfer=transfer,current_source_freshness=current,nested_browser_pages=children,prospective_recovery=prospective,timing_trees=timing,morning_brief=morning,terminal_diagnosis=terminal,unreachable_packaged_html=orphans,additional_packaged_pages_checked=sorted(set(extra)-set(children)),external_network_requests=0,missing_http_assets=0,uncaught_page_errors=0)
    write(qa/'verified.json',receipt);return receipt

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('zip',type=Path);p.add_argument('--out',type=Path,help='QA output and temporary extraction directory on the HDD')
    a=p.parse_args();out=(a.out or a.zip.parent/'bundle_qa').resolve();v=run(a.zip,out)
    print(json.dumps(dict(zip_sha256=v['zip_sha256'],files=v['zip_members'],nested_pages=len(v['nested_browser_pages']),sibling=v['same_motion'],receipt=str(out/'verified.json')),indent=2))
