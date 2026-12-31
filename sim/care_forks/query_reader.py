"""Display measured plan progress when the same motor renews at its old or delayed time."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile
import numpy as np
from PIL import Image
from study import ROOT,HERE,record,digest
from query_phase import OUT,ARMS
from query_grade import verify
from factor_reader import DOC

def make():
    result=verify();out=ROOT/'reader/phase-completion';out.mkdir(parents=True,exist_ok=True);films=out/'frames';films.mkdir(exist_ok=True);gallery=[]
    for c in result['all_cases']:
        runs=[]
        for a in ARMS:
            with np.load(OUT/'branches'/(c['id']+'_'+a+'.npz'))as z:
                fr=z['front_film'];wr=z['wrist_film'];pic=films/(c['id']+'_'+a+'.webp')
                if not pic.exists():Image.fromarray(np.vstack([np.concatenate(fr,1),np.concatenate(wr,1)])).save(pic,'WEBP',lossless=True,method=1)
                f=int(z['fork']);q=int(z['due']);f0=max(0,f);lo=max(0,f0-8);hi=min(int(z['steps']),f0+20);ticks=np.arange(lo,hi)
                # The two actual traces under the cameras show plan phase and paid query impulses.
                runs.append(dict(path=str(pic.relative_to(out)),frames=z['frames'].tolist(),size=fr.shape[1],steps=int(z['steps']),goals=int(z['goal']),calls=len(z['launch']),
                    lag=(ticks-f0).tolist(),native_jaw=(np.isin(ticks,z['launch']).astype(int)*2-1).tolist(),xyz_cmd=(z['phase'][lo:hi]/6).tolist()))
        gallery.append(dict(id=c['id'],event=max(f,0),tag='reached'if f>=0 else'unreached',offset=q,arms=runs))
    (out/'data.js').write_text('const cases='+json.dumps(gallery,separators=(',',':'))+';')
    m=result['strict'];values=', '.join(str(v)for v in m['counts']);inter=m['interaction']*100;lo,hi=np.asarray(m['interval'])*100
    text=f"{result['completed']}/{result['registered']} registered cases completed; {m['n']} exact reached forks. Goals across normal/grid, slow/grid, normal/late and slow/late are {values}. The estimated speed × query-time interaction is {inter:+.1f} percentage points, with a task-cluster interval {lo:.1f} to {hi:.1f}."
    names=('Ordinary speed · original query','Half speed · original query','Ordinary speed · delayed query','Half speed · delayed query')
    rows=[]
    for i,name in enumerate(names):
        measured=[r['metrics'][i]['phase_before_query'] for r in result['all_cases'] if r['strict']]
        attained=[value for value in measured if value is not None]
        phase_label=', '.join(f'{value:g}' for value in sorted(set(attained))) or '—'
        rows.append(f'<tr><td>{name}</td><td>{m["counts"][i]}/{m["n"]}</td><td>{m["calls"][i]:,}</td><td>{m["controls"][i]:,}</td><td>{phase_label} ({len(attained)} observed)</td></tr>')
    table=('<div style="overflow:auto"><table cellpadding="6"><thead><tr><th>Intervention</th><th>Official goals</th>'
           '<th>Planner queries</th><th>Applied controls</th><th>Old plan position at next query</th></tr></thead>'
           '<tbody>'+''.join(rows)+'</tbody></table></div>')
    moved=m['rescheduling_while_slow']
    detail=(f'<p>Holding the four half-speed commands fixed, postponing the next query rescued {moved["gains"]} starts '
            f'and spoiled {moved["losses"]}. Each policy schedules one query at the original or delayed time. '
            'Episodes can end at different controls, so their total query counts can differ.</p>')
    doc=DOC.replace('Arm and jaw timing','Plan progress and query time').replace('Was it the arm, or the gripper?','Does the next query interrupt the slowed plan?')
    a=doc.index('<p>At the first impending');b=doc.index('<p>__INTRO__',a)
    doc=doc[:a]+'<p>One preselected event slows four command advances to half speed. Independently, the first regular camera query either stays at its normal time or arrives two controls later. Every subsequent query returns to the old calendar. The slow/late branch therefore completes exactly ten positions of its old plan at requery, just like the ordinary on-grid policy.</p>'+doc[b:]
    doc=doc.replace('<p>__INTRO__</p>','<p>'+text+'</p>'+table+detail).replace(' and unsupported physical starts',' physical starts').replace('Selecting the stable comparison uses the original recorded plan history; it describes a diagnostic comparison.','All four branches use the same frozen motor and original measured camera histories.')
    doc=doc.replace("const full=['Normal','Slow arm + jaw','Slow arm only','Slow jaw only','Hold both']","const full=['Normal · original query','Slow · original query','Normal · delayed query','Slow · delayed query']")
    doc=doc.replace("active.tag==='flip'?'ACT predicted a jaw change '+active.offset+' controls ahead.':'Stable jaw, time-matched comparison.'","active.tag==='reached'?'Fork at '+active.event+' · original query due '+active.offset+' · delayed query '+(active.offset+2):'Episode ended before its registered fork.'")
    doc=doc.replace('the green line shows applied jaw sign; purple shows the magnitude of the applied translation command.','the green impulses are actual paid queries; purple shows the attained within-plan phase.')
    (out/'index.html').write_text(doc)
    for k in ('summary.json','protocol.json','roster.json','runtime_lock.json','capacity_release.json','native_complete.json','transport.jsonl'):shutil.copyfile(OUT/k,out/k)
    record(out/'verified.json',dict(cases=len(gallery),futures=4*len(gallery),native=digest(OUT/'summary.json'),films=len(list(films.glob('*.webp')))))

def pack():
    make();r=ROOT/'reader';sub=r/'phase-completion';main=r/'results.html';text=main.read_text();link='<a href="phase-completion/index.html">Phase-preserving requery</a>'
    if link not in text:main.write_text(text.replace('</nav>',' · '+link+'</nav>',1))
    prior=ROOT/'care-study-complete.zip';assert digest(prior)==json.loads((ROOT/'complete_archive_verified.json').read_text())['sha']
    target=ROOT/'care-study-with-phase-confirmation.zip';tmp=target.with_suffix('.part');checks={}
    with zipfile.ZipFile(prior)as old,zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1)as z:
        for n in old.namelist():
            b=main.read_bytes()if n=='results.html'else old.read(n);z.writestr(n,b);checks[n]=hashlib.sha256(b).hexdigest()
        for f in sorted(sub.rglob('*')):
            if f.is_file():n=str(f.relative_to(r));z.write(f,n);checks[n]=digest(f)
    with zipfile.ZipFile(tmp)as z:
        assert len(z.namelist())==len(checks)and z.testzip()is None
        for n,v in checks.items():assert hashlib.sha256(z.read(n)).hexdigest()==v
    tmp.replace(target)
    import sys
    sys.path.insert(0,str(HERE.parents[1]/'artifacts/overnight_physics'));from check_bundle import browser
    qa=ROOT/'portable_qa'
    with tempfile.TemporaryDirectory(dir=qa)as t:
        d=Path(t);unpacked=d/'reader'
        with zipfile.ZipFile(target)as z:z.extractall(unpacked)
        with browser(d/'chrome')as c:
            c.go((unpacked/'results.html').as_uri());assert c.evaluate('document.querySelector(\'a[href="phase-completion/index.html"]\')!==null')
            c.go((unpacked/'phase-completion/index.html').as_uri())
            count=c.evaluate('cases.length')
            qa_result=dict(case_count=count,checked_ids=[],camera_panels_per_case=8)
            for row_index in (0,count-1):
                target_js="""(async()=>{
                    E('id').selectedIndex=INDEX;select()
                    await Promise.all(imgs.map(im=>im.decode()))
                    E('time').value=E('time').max;draw()
                    E('grid').scrollIntoView({block:'center'})
                    await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)))
                    const panels=[...document.querySelectorAll('.photos canvas')]
                    if (imgs.length!==4||panels.length!==8) throw Error('Missing views')
                    return {id:active.id,ratio:devicePixelRatio,panels:panels.map(canvas=>{
                        const r=canvas.getBoundingClientRect();return [r.left,r.top,r.right,r.bottom]})}
                })()"""
                scene=c.evaluate(target_js.replace('INDEX',str(row_index)))
                png=qa/('phase-completion-'+str(row_index)+'.png');c.screenshot(png)
                with Image.open(png) as screenshot:
                    for rect in scene['panels']:
                        left,top,right,bottom=(round(float(x)*scene['ratio']) for x in rect)
                        assert 0<=left<right<=screenshot.width and 0<=top<bottom<=screenshot.height
                        pixels=np.asarray(screenshot.crop((left+2,top+2,right-2,bottom-2)).convert('RGB'))
                        assert len(np.unique(pixels.reshape(-1,3),axis=0))>=10
                qa_result['checked_ids'].append(scene['id'])
            assert not c.errors
    record(ROOT/'phase_complete_archive_verified.json',dict(file=target.name,sha256=digest(target),bytes=target.stat().st_size,members=len(checks),browser=qa_result,native=digest(OUT/'summary.json')),True)
if __name__=='__main__':pack()
