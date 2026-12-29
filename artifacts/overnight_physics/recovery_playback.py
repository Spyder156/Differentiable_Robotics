"""Exercise live branch films and learned utility coordinates in the offline reader."""
import base64
import json
import time


def check(root, call, js):
    page = root/"encoder_ablation/recovery_credit/reader"
    if not (page/"index.html").is_file():
        return
    call("Page.navigate",url=(page/"index.html").resolve().as_uri())
    for _ in range(100):
        if js("typeof STUDY!=='undefined' && typeof current!=='undefined' && !!current"):break
        time.sleep(.1)
    assert js("STUDY.cases.length===180")
    offline=call("Runtime.evaluate",awaitPromise=True,returnByValue=True,expression="""(async()=>{await Promise.all(Object.values(current.branches).flatMap(p=>[p.rgb,p.wrist]).map(k=>assets[k].decode()));return Object.keys(assets).length})()""")
    assert offline["result"]["value"]>=4
    call("Page.navigate",url="http://127.0.0.1:8851/encoder_ablation/recovery_credit/reader/index.html")
    for _ in range(100):
        if js("typeof STUDY!=='undefined' && typeof current!=='undefined' && !!current"):break
        time.sleep(.1)
    result=call("Runtime.evaluate",awaitPromise=True,returnByValue=True,expression="""(async()=>{
      const result=[];
      for(const f of ['all','gain','loss','gd','dg','same']){
        el('filter').value=f;populate();const matches=active.length;
        if(!matches)throw Error('No eligible case '+f);
        const selected=f==='all'?Array.from({length:matches},(_,i)=>i):[0];
        for(const i of selected){
          choose(i);el('time').value=Math.min(+el('time').max,current.decision+24);draw();
          const catalogs=Object.values(current.branches).flatMap(p=>[p.rgb,p.wrist]);
          await Promise.all(catalogs.map(s=>assets[s].decode()));
          draw();const corners=[];
          for(const [m,p]of Object.entries(current.branches))for(const v of ['rgb','wrist']){
            const a=el(m+'-'+v).getContext('2d').getImageData(0,0,64,64).data;
            if(!a.some((x,k)=>k%4===0&&x<150)||!a.some((x,k)=>k%4===1&&x>35))throw Error('Empty source image');
            corners.push(assets[p[v]].naturalWidth)
          }
          for(const kind of ['turn','direct'])for(const seed of [11,22,33]){
            el('kind').value=kind;el('seed').value=String(seed);heat();
            if(!el('equation').textContent.includes('192'))throw Error('Missing coordinates')
          }
          result.push({id:current.id,filter:f,matches,sourceWidths:corners});
        }
      }
      el('filter').value='gain';populate();el('kind').value='turn';el('seed').value='11';heat();
      return result})()""")
    assert "exceptionDetails" not in result,result
    rows=result["result"]["value"]
    assert len(rows)==185 and all(x["sourceWidths"]==[512]*4 for x in rows)
    (page/"browser.json").write_text(json.dumps({"cases":180,"image_files":720,"coordinate_sums_per_case":6,"checks":rows},indent=2))
    viewport=call("Page.captureScreenshot",format="png",captureBeyondViewport=True)["data"]
    (page/"preview.png").write_bytes(base64.b64decode(viewport))

