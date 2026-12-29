"""Verify the portable two-camera reader or seal a fresh prediction ledger."""
import argparse
import base64
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import urllib.request
import zipfile
from datetime import datetime,timezone

import numpy as np
import websocket

from score import read,save,sha


def address_browser(report,trace=False):
    with tempfile.TemporaryDirectory(dir=report.parent) as temp:
        args=["google-chrome","--headless=new","--no-sandbox","--disable-gpu","--disable-background-networking",
              "--no-first-run","--remote-allow-origins=*","--user-data-dir="+temp,"--remote-debugging-port=0",
              "--window-size=1350,1050",(report/"index.html").as_uri()]
        p=subprocess.Popen(args,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            port=Path(temp)/"DevToolsActivePort"
            for _ in range(120):
                if port.exists():break
                time.sleep(.1)
            tabs=json.load(urllib.request.urlopen("http://127.0.0.1:"+port.read_text().splitlines()[0]+"/json/list"))
            ws=websocket.create_connection(next(t["webSocketDebuggerUrl"] for t in tabs if t["url"]==args[-1]),suppress_origin=True,timeout=45)
            count=0
            def command(method,params):
                nonlocal count
                count+=1;ws.send(json.dumps(dict(id=count,method=method,params=params)))
                while True:
                    ans=json.loads(ws.recv())
                    if ans.get("id")==count:return ans["result"]
            for _ in range(100):
                ready_test="typeof DATA!=='undefined'&&DATA.ids.length===45" if trace else "typeof DATA!=='undefined'&&active.length===12"
                ready=command("Runtime.evaluate",dict(expression=ready_test))
                if ready["result"].get("value"):break
                time.sleep(.1)
            script="""(async()=>{
              let tested=0;
              for (const group of ['original','replication']){
                $('cohort').value=group;cohortSelect();
                for(let i=0;i<active.length;i++){
                  $('which').value=i;pairSelect();
                  for(const t of [0,19]){
                    $('time').value=t;await draw();
                    for(const c of document.querySelectorAll('canvas')){const x=c.getContext('2d').getImageData(0,0,128,128).data;
                      if(!x.some((v,k)=>k%4<3&&v>90)||!x.some((v,k)=>k%4<3&&v<90))throw Error('Missing frame')}
                    if(!$('tick').textContent.includes((t+1)+'/20'))throw Error('Timeline mismatch')
                    tested++;
                  }
                }
              }
              for(const g of ['all','familiar','excluded'])for(const r of ['mixer','linear','gaussian']){
                $('group').value=g;$('estimator').value=r;table();if($('cells').children.length!==9)throw Error('Missing rows');
              }$('group').value='all';$('estimator').value='mixer';table();$('which').value=0;pairSelect();await draw();
              return {pair_time_checks:tested,camera_displays:4,cases:DATA.pairs.length,distinct_films:2*Object.keys(DATA.observations).length};
            })()"""
            if trace:
                script="""(async()=>{
                  let checks=0;
                  for(let i=0;i<DATA.ids.length;i++)for(const surface of ['true','exchanged']){
                    idx=i;$('case').value=i;$('second').value=surface;$('tick').value=19;draw();await cameras();
                    if($('values').rows.length!==2||!$('goal').textContent||!$('caption').textContent.includes('73.5%'))throw Error('Missing evidence');
                    for(const k of ['exterior','wrist','path']){
                      const canvas=$(k),x=canvas.getContext('2d').getImageData(0,0,canvas.width,canvas.height).data;
                      if(!x.some((v,j)=>j%4<3&&v>80)||!x.some((v,j)=>j%4<3&&v<70))throw Error('Blank '+k)
                    }
                    checks++;
                  }
                  idx=0;$('case').value=0;$('second').value='true';draw();await cameras();
                  return {case_surface_checks:checks,native_histories:DATA.ids.length,camera_films:2*DATA.ids.length};
                })()"""
            response=command("Runtime.evaluate",dict(returnByValue=True,awaitPromise=True,expression=script))
            assert "exceptionDetails"not in response,response
            if trace:assert response["result"]["value"]["case_surface_checks"]==90
            else:assert response["result"]["value"]["pair_time_checks"]==56
            snap=command("Page.captureScreenshot",dict(format="png"))
            (report/"preview.png").write_bytes(base64.b64decode(snap["data"]))
            ws.close();return response["result"]["value"]
        finally:p.terminate();p.wait(timeout=10)


def verify_reader(base):
    root=base/"sensor_readout";report=root/"report"
    records=address_browser(report)
    pack=root/"sensor-readout-reader.zip"
    with zipfile.ZipFile(pack,"w",zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p in sorted(report.iterdir()):z.write(p,p.name)
    with tempfile.TemporaryDirectory(dir=root)as tmp,zipfile.ZipFile(pack)as z:
        z.extractall(tmp)
        assert all(sha(Path(tmp)/f.name)==sha(f) for f in report.iterdir())
    save(root/"verified.json",dict(browser=records,reader_sha256=sha(pack),reader_bytes=pack.stat().st_size,
         scores_sha256=sha(root/"scores.json"),decision_lock=sha(root/"decision_lock.json"),
         reproduction="All native paired endpoints are taken from existing independently verified futures; no new rollouts."))


def copy_code(directory):
    src=Path(__file__).parent;destination=directory/"code";destination.mkdir(exist_ok=True)
    for f in sorted(src.iterdir()):
        if f.is_file():shutil.copy(f,destination/f.name)


def lock_weights(base):
    root=base/"sensor_readout";p=root/"third";copy_code(p)
    logs=read(p/"audit.json")
    assert len(logs["fits"])==12 and logs["exchange_changed"]==28
    assert len(list(p.glob("*.pt")))==13 and sha(p/"source.npz")==logs["source"]
    assert sha(p/"third_protocol.json")==logs["protocol"] and sha(p/"code/third_model.py")==logs["code"]
    a={f.name:sha(f) for f in sorted(p.glob("*.pt"))}
    b={f.name:sha(f) for k in ("wrist","fingers")for f in sorted((root/"fits").glob(k+"_*.pt"))}
    save(p/"weight_lock.json",dict(utc=datetime.now(timezone.utc).isoformat(),new_goals_received=False,
         protocol=sha(p/"third_protocol.json"),parent_roster=sha(base/"recovery_third/cases.jsonl"),model_code=logs["code"],
         support=logs["source"],initial_reference_and_weights=a,single_sensor_baselines=b,fit_audit=sha(p/"audit.json"),
         single_sensor_decision_lock=sha(root/"decision_lock.json")))


def lock_decisions(base):
    root=base/"sensor_readout";p=root/"third";d=read(p/"decisions.json")
    cases=[json.loads(line)["id"] for line in (base/"recovery_third/cases.jsonl").read_text().splitlines()]
    assert len(cases)==45 and [x["id"] for x in d["rows"]]==cases
    expected={"angle_intact","angle_true","angle_exchanged","direct_true","magnitude_true","fingers","wrist"}
    assert set(d["models"])==expected and sorted(d["seeds"])==[11,22,33]
    for r in d["rows"]:
        assert set(r["utilities"])==expected and set(r["choices"])==expected and set(r["per_seed"])==expected
        for method in expected:
            v=r["utilities"][method];assert np.isfinite(v) and len(r["per_seed"][method])==3
            assert (int(v>0)==r["choices"][method]) and abs(np.mean(r["per_seed"][method])-v)<1e-7
    assert d["packet"]==sha(p/"new.npz")
    save(p/"decision_lock.json",dict(utc=datetime.now(timezone.utc).isoformat(),decisions_sha256=sha(p/"decisions.json"),
         weight_lock_sha256=sha(p/"weight_lock.json"),protocol=sha(p/"third_protocol.json"),roster=sha(base/"recovery_third/cases.jsonl"),
         sensor_receipt=sha(base/"recovery_third/prefix_verified.json"),sensor_packet_sha256=d["packet"],n=45,models=sorted(expected),
         primary=["angle_true","direct_true"],new_native_goals_received=False,fit_support=60))


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("base",type=Path);parser.add_argument("stage",choices=("reader","weights","decisions","trace"))
    args=parser.parse_args()
    if args.stage=="trace":
        root=args.base/"sensor_readout/third";save(root/"trace_browser.json",address_browser(root/"reader",trace=True))
    else:{"reader":verify_reader,"weights":lock_weights,"decisions":lock_decisions}[args.stage](args.base)
