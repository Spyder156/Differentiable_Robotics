"""Check the study's 96 matched sensory histories in a real browser."""
import base64
import json
import time


def check(root,call,js):
    viewer=root/"token_maturity/reader"
    if not (viewer/"index.html").is_file():return
    call("Page.navigate",url="http://127.0.0.1:8851/token_maturity/reader/")
    for _ in range(100):
        if js("typeof INSPECT!=='undefined' && typeof now!=='undefined' && !!now"):break
        time.sleep(.1)
    result=call("Runtime.evaluate",awaitPromise=True,returnByValue=True,expression="""(async()=>{
      const rows=[];
      for(const f of ['all','wins','losses','both','neither']){
        $('filter').value=f;filterCases();
        const total=group.length;
        const chosen=f==='all'?Array.from({length:total},(_,i)=>i):[0];
        for(const i of chosen){
          select(i);await Promise.all(rules.map(k=>cache[now[k].file].decode()));draw();
          for(const k of rules){const c=$(k).getContext('2d'),p=c.getImageData(0,0,128,128).data;
            if(!p.some((x,j)=>j%4===0&&x<150)||!p.some((x,j)=>j%4===0&&x>50))throw Error('Unreadable '+k)}
          if(now.first&&($('slots').children.length!==12||now.first.now_gap!==0||$('commands').rows.length!==2))throw Error('Incomplete memory or commands');
          rows.push({id:now.id,filter:f,matched:total,first:now.first_change,controls:now.matching_controls});
        }
      }$('filter').value='wins';filterCases();return rows
    })()""")
    assert "exceptionDetails" not in result,result
    rows=result["result"]["value"];assert len(rows)==100
    counts={k:next(x["matched"] for x in rows if x["filter"]==k) for k in ("all","wins","losses","both","neither")}
    assert counts=={"all":96,"wins":28,"losses":1,"both":41,"neither":26},counts
    (viewer/"browser.json").write_text(json.dumps({"eligible_cases":96,"physical_films":192,"checks":rows},indent=2))
    png=call("Page.captureScreenshot",format="png",captureBeyondViewport=True)["data"]
    (viewer/"preview.png").write_bytes(base64.b64decode(png))

