"""Validate local and direct-file recovery replays and actual gripper/goal values."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import zipfile
from functools import partial
from http.server import ThreadingHTTPServer
from threading import Thread

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'artifacts/overnight_physics'))
from check_bundle import browser, PIXELS, LocalHandler
from common import save,digest,read


def historic(c):
    return c.evaluate("""(async()=>{"""+PIXELS+"""
      $('subset').value='all';$('subset').dispatchEvent(new Event('change'));
      if($('trial').options.length!==90)throw Error('Incomplete roster');
      let cells=0,views=0;const ids=new Set;
      for(const opt of $('trial').options){
        $('trial').value=opt.value;$('trial').dispatchEvent(new Event('change'));ids.add(row.id);
        for(const cam of ['rgb','wrist']){
          $('view').value=cam;$('view').dispatchEvent(new Event('change'));
          await Promise.all(cards.map(v=>v.im.decode()));
          for(const k of ['early','late','finish']){
            $(k).click();const expect=k==='finish'?Math.max(...Object.values(row.arms).map(x=>x.steps)):row[k];
            if(+$('time').value!==expect)throw Error('Wrong physical tick');
            for(const item of cards){
              photo(item.cv);cells++;const tt=Math.min(expect,item.a.steps);
              if(!item.note.textContent.includes(labels[item.m.stage[tt]]))throw Error('Wrong named physical stage');
              if(expect>=item.a.steps&&item.stamp.textContent.indexOf('endpoint')<0)throw Error('Missing native terminal state');
            }
          }
          views++;
        }
      }
      let compared=0,fcells=0;
      if(gallery.length!==36)throw Error('Missing common starts');
      for(const r of gallery){
        $('foundationCase').value=r.id;$('foundationCase').dispatchEvent(new Event('change'));
        for(const seed of ['11','22','33']){$('foundationSeed').value=seed;$('foundationSeed').dispatchEvent(new Event('change'));
          await Promise.all(fmovies.map(x=>x.im.decode()));
          for(const tick of [0,Math.floor(+$('ftime').max/2),+$('ftime').max]){$('ftime').value=tick;fdraw();for(const x of fmovies){photo(x.cv);fcells++;}}
          if(!fmovies.every(x=>x.note.textContent.includes('endpoint')))throw Error('Unexpected foundation terminal frame');
          compared++;
        }
      }
      const foundations=[];
      for(const opt of $('foundationPanel').options){$('foundationPanel').value=opt.value;$('foundationPanel').dispatchEvent(new Event('change'));
        if($('foundationTable').querySelectorAll('tr').length<3)throw Error('Missing baseline evidence');foundations.push(opt.value);}
      return {cases:ids.size,real_camera_views:views,physical_stage_canvas_checks:cells,foundation_pairs:compared,foundation_canvas_checks:fcells,foundations};
    })()""")


def prospective(c):
    return c.evaluate("""(async()=>{"""+PIXELS+"""
      if(!window.RECOVERY.fresh)return null;
      const {rows}=window.RECOVERY.fresh;let canvases=0,matrices=0,comparisons=0,realized=0;
      for(const row of rows){
        $('pcase').value=row.id;$('pcase').dispatchEvent(new Event('change'));
        for(const alternative of ['early_refresh','late_refresh','early_retry','late_retry']){
          $('parm').value=alternative;$('parm').dispatchEvent(new Event('change'));
          const selected=row.arms[alternative];comparisons++;
          for(const camera of ['rgb','wrist']){
            $('pview').value=camera;$('pview').dispatchEvent(new Event('change'));
            // Decode the exact assets currently selected by the controls; then redraw using the same tick.
            await Promise.all([row.arms.carry,selected].map(async a=>{let im=new Image;im.src=a.film[camera];await im.decode()}));
            $('prospectiveJump').click();if(+$('prospectiveTick').value!==Math.max(0,selected.fork))throw Error('Wrong fork');
            let pictures=[...$('prospectiveFilms').querySelectorAll('canvas')];if(pictures.length!==2)throw Error('Wrong future count');
            for(let im of pictures){photo(im);canvases++;}
            $('prospectiveEnd').click();for(let im of pictures){photo(im);canvases++;}
            if(![...$('prospectiveFilms').querySelectorAll('small')].every(x=>x.textContent.includes('endpoint')))throw Error('Missing terminal view');
          }
          const proposal=row.plan[alternative.split('_')[0]+'_refresh'];
          if(proposal){realized++;let tb=[...$('planNumbers').querySelectorAll('table')];if(tb.length!==2)throw Error('Missing plan matrix');
            for(const [bi,mat] of [proposal.retained_five,proposal.fresh_five].entries())for(const [i,line] of mat.entries())for(const [j,v] of line.entries()){
              let cell=tb[bi].rows[i+1].cells[j+1].textContent;if(cell!==v.toFixed(2))throw Error('Displayed value differs from native proposal');matrices++;}}
        }
      }
      return {cases:rows.length,alternative_pairs:comparisons,colored_canvas_cells:canvases,verified_printed_plan_values:matrices,realized};
    })()""")


def learned(c,study,dest):
    result=c.evaluate("""(async()=>{"""+PIXELS+"""
      const d=window.RECOVERY.trained;if(!d||!Object.keys(d.summary.motor_vs_ordinary).length)return null;
      let pairs=0,cells=0;const unique=new Set,gray={};let seeds=Object.keys(d.summary.motor_vs_ordinary);
      async function measured(canvas,r,cam,tick){
        try{photo(canvas);return}catch(e){
          const im=new Image();im.src=r.film[cam];await im.decode();
          const t=Math.max(0,r.film.ticks.filter(k=>k<=tick).length-1),w=r.film.w,h=r.film.h;
          const expected=document.createElement('canvas');expected.width=w;expected.height=h;
          expected.getContext('2d').drawImage(im,(t%8)*w,Math.floor(t/8)*h,w,h,0,0,w,h);
          const x=canvas.getContext('2d').getImageData(0,0,w,h).data,y=expected.getContext('2d').getImageData(0,0,w,h).data;
          if(x.some((v,i)=>v!==y[i]))throw Error('Displayed grayscale image differs from its native montage');
          gray[r.film[cam]]={arm:r.actor+'_'+r.policy,id:r.id,view:cam,image:r.film[cam]};
        }
      }
      for(const seed of seeds){$('motorSeed').value=seed;$('motorSeed').dispatchEvent(new Event('change'));
        if($('motorTrial').options.length!==90)throw Error('Incomplete corrected/ordinary motor cohort');
        for(const item of $('motorTrial').options){const key=item.value;unique.add(key);pairs++;$('motorTrial').value=key;$('motorTrial').dispatchEvent(new Event('change'));
          const a=d.rows['corrected_'+seed+'_fixed'][key],b=d.rows['ordinary_'+seed+'_fixed'][key];
          for(const cam of ['rgb','wrist']){$('motorCamera').value=cam;$('motorCamera').dispatchEvent(new Event('change'));
            await Promise.all([a,b].map(async r=>{const i=new Image;i.src=r.film[cam];await i.decode()}));
            for(const tick of [0,Math.floor(+$('learnedTick').max/2),+$('learnedTick').max]){
              $('learnedTick').value=tick;$('learnedTick').dispatchEvent(new Event('input'));for(const [j,v] of [...$('learnedFilms').querySelectorAll('canvas')].entries()){await measured(v,[b,a][j],cam,tick);cells++;}}
            if(![...$('learnedFilms').querySelectorAll('small')].every(v=>v.textContent.includes('endpoint')))throw Error('Motor terminal not rendered');}
        }
      }
      let timingPairs=0,timingImages=0;
      if(seeds.includes('11')){$('motorSeed').value='11';$('motorSeed').dispatchEvent(new Event('change'));
        for(const method of $('motorCompare').options){if(method.value==='motor')continue;
          $('motorCompare').value=method.value;$('motorCompare').dispatchEvent(new Event('change'));
          for(const item of $('motorTrial').options){const key=item.value;$('motorTrial').value=key;$('motorTrial').dispatchEvent(new Event('change'));timingPairs++;
            const worlds=[d.rows.corrected_11_fixed[key],d.rows[method.value][key]];
            for(const cam of ['rgb','wrist']){$('motorCamera').value=cam;$('motorCamera').dispatchEvent(new Event('change'));
              await Promise.all(worlds.map(async w=>{const img=new Image();img.src=w.film[cam];await img.decode()}));$('learnedEnd').click();
              if(+$('learnedTick').value!==Math.max(...worlds.map(w=>w.steps)))throw Error('Wrong learned clock endpoint');
              for(const [j,v] of [...$('learnedFilms').querySelectorAll('canvas')].entries()){await measured(v,worlds[j],cam,+$('learnedTick').max);timingImages++}
            }
          }
        }
      }
      return {seeds,paired_native_starts:pairs,unique_starts:unique.size,colored_canvases:cells,same_weight_pairs:timingPairs,same_weight_terminal_cameras:timingImages,low_chroma_native_montages:Object.values(gray)};
    })()""")
    if result and result['low_chroma_native_montages']:
        import numpy as np
        from native_branches import sheet
        with TemporaryDirectory(dir='/dev/shm') as scratch:
            path=Path(scratch)/'source.webp'
            for film in result['low_chroma_native_montages']:
                with np.load(study/'native/test/live'/film['arm']/(film['id']+'.npz')) as source:
                    sheet(path,source[film['view']])
                assert digest(path)==digest(dest/film['image']),film
    return result

def extra(c,url,native=None):
    c.go(url)
    result=c.evaluate("""(async()=>{"""+PIXELS+"""
      let n=0;const unique=new Set,grayscale=[];
      for(const row of study.cases){
        select.value=row.id;select.dispatchEvent(new Event('change'));unique.add(row.id);
        if(cards.length!==axes.length)throw Error('Missing physical alternative');
        await Promise.all(cards.map(v=>v.im.decode()));
        for(const t of [0,Math.floor(+time.max/2),+time.max]){
          time.value=t;paint();
          for(const [i,{canvas,r,line}] of cards.entries()){for(const y of [0,64]){const small=document.createElement('canvas');small.width=64;small.height=64;
            const ctx=small.getContext('2d');ctx.drawImage(canvas,0,y,64,64,0,0,64,64);
            try{photo(small)}catch(err){
              const bytes=ctx.getImageData(0,0,64,64).data;
              const hash=await crypto.subtle.digest('SHA-256',bytes);
              const frame=Math.max(0,r.frames.filter(f=>f<=t).length-1);
              grayscale.push({id:row.id,arm:axes[i],frame,view:y===0?'rgb':'wrist',hash:[...new Uint8Array(hash)].map(v=>v.toString(16).padStart(2,'0')).join('')})}
            n++;}
            let ix=r.frames.findIndex(v=>v>t);let at=r.frames[ix<0?r.frames.length-1:Math.max(ix-1,0)];
            if(!line.textContent.includes('Recorded tick '+at))throw Error('Wrong displayed source frame');}
        }
      }
      return {cases:unique.size,arms:axes.length,physical_camera_cells:n,low_chroma_checks:grayscale};
    })()""")
    if result['low_chroma_checks']:
        import hashlib
        import numpy as np
        from PIL import Image
        assert native is not None,(url,result['low_chroma_checks'])
        for frame in result['low_chroma_checks']:
            folder=native[frame['arm']] if isinstance(native,dict) else native/frame['arm']
            with np.load(folder/(frame['id']+'.npz')) as raw:
                source=Image.fromarray(raw[frame['view']][frame['frame']]).resize((64,64)).convert('RGBA')
            assert hashlib.sha256(source.tobytes()).hexdigest()==frame['hash'],frame
    return result

def same_motor(c,url):
    c.go(url)
    return c.evaluate("""(async()=>{"""+PIXELS+"""
      let images=0;
      for(const opt of cases.options){cases.value=opt.value;change();
        for(const tick of [0,Math.floor(+slider.max/2),+slider.max]){slider.value=tick;show();
          const frames=[...get('cards').querySelectorAll('img')];if(!frames.length)throw Error('Missing same-actuator camera');
          await Promise.all(frames.map(x=>x.decode()));for(const im of frames){const c=document.createElement('canvas');c.width=im.naturalWidth;c.height=im.naturalHeight;
            c.getContext('2d').drawImage(im,0,0);photo(c);images++;}
        }
      }
      const links=[...document.querySelectorAll('a[href]')].map(a=>a.getAttribute('href'));
      return {shown_cases:cases.options.length,real_camera_checks:images,local_evidence_links:links};
    })()""")


def persistent(c,url):
    c.go(url)
    return c.evaluate("""(async()=>{"""+PIXELS+"""
      let n=0,pictures=0;const ids=Object.keys(names),cam=[...document.querySelectorAll('.replay-pair canvas')];
      if(D.rows.length!==90||ids.length!==9||cam.length!==2)throw Error('Missing persistent native endpoint');
      const change=e=>e.dispatchEvent(new Event('change'));
      for(const r of D.rows){
        document.querySelector('#which').value=plays.findIndex(x=>x.id===r.id&&x.modes.length===9);change(document.querySelector('#which'));
        for(let j=0;j<ids.length;j++){const a=ids[j],b=ids[(j+1)%ids.length],sel=[...document.querySelectorAll('.replay-pair select')];
          sel[0].value=a;sel[1].value=b;change(sel[1]);await Promise.all([a,b].map(async k=>{const im=new Image();im.src='motion/'+r.id+'_'+k+'.webp';await im.decode()}));
          const time=document.querySelector('#native-time');
          for(const step of [0,Math.floor(+time.max/2),+time.max]){time.value=step;time.dispatchEvent(new Event('input'));for(const k of cam){photo(k);pictures++}}
          if(+time.max!==Math.max(r.outcomes[a].steps,r.outcomes[b].steps))throw Error('Wrong terminal time');n++;
        }
      }
      let reflexCases=0,reflexFilms=0;
      if(D.extras.reflex_detail){
        const select=document.querySelector('#reflex-start');
        if(select.options.length!==45)throw Error('Incomplete physical reset cohort');
        for(const opt of select.options){
          select.value=opt.value;change(select);reflexCases++;
          const films=[...document.querySelectorAll('#reflex-sequences img')];
          if(films.length!==2)throw Error('Missing generic or learned reset');
          for(const im of films){await im.decode();const cv=document.createElement('canvas');cv.width=im.naturalWidth;cv.height=im.naturalHeight;
            cv.getContext('2d').drawImage(im,0,0);photo(cv);reflexFilms++}
        }
      }
      return {cases:D.rows.length,distinct_native_trajectories:D.rows.length*ids.length,synchronized_pairs:n,real_montage_cells:pictures,
              generic_reset_cases:reflexCases,generic_reset_comparison_films:reflexFilms};
    })()""")


def visibility(c,url):
    c.go(url)
    return c.evaluate("""(async()=>{"""+PIXELS+"""
      let cells=0,decisions=0,trials=0;
      for(const panel of Object.keys(V)){$('panel').value=panel;groups();$('group').value='all';display();
        for(const r of V[panel].rows){$('case').value=r.id;detail();trials++;
          if(!$('truth').textContent.includes('tick '+r.late+' '))throw Error('Incorrect measured grasp tick');
          for(const lab of ['grasp','held_lift']){$('label').value=lab;detail();for(const [j,[k,v]] of Object.entries(r.scores[lab]).entries()){
            const row=$('choices').rows[j];if(row.cells[1].textContent!==fmt(v)||row.cells[2].textContent!==(v>0?'Positive':'Negative'))throw Error('Wrong probe score');decisions++;
          }}
          for(const cam of ['0','1']){$('cam').value=cam;detail();const photos=[...$('frames').querySelectorAll('img')];if(photos.length!==3)throw Error('Missing observed times');
            await Promise.all(photos.map(im=>im.decode()));for(const [j,im] of photos.entries()){const cv=document.createElement('canvas');cv.width=im.naturalWidth;cv.height=im.naturalHeight;cv.getContext('2d').drawImage(im,0,0);photo(cv);if(!im.src.endsWith(r.images[j].files[+cam]))throw Error('Wrong camera');cells++;}
          }
        }
      }
      return {panels:Object.keys(V),eligible_cases:trials,diagnostic_choices:decisions,real_camera_frames:cells};
    })()""")


def all_directions(c,url):
    c.go(url)
    return c.evaluate("""(()=>{let n=0,g=0;for(const dom of Object.keys(d)){$('domain').value=dom;
      for(const group of ['all','represented','withheld']){
        if(![...$('group').options].some(o=>o.value===group))continue;
        $('group').value=group;render();g++;const p=d[dom].panels[group];
        if($('methods').rows.length!==Object.keys(methods).length)throw Error('Missing matched readout');
        for(const spec of $('case').options){$('case').value=spec.value;detail();const r=d[dom].rows.find(q=>q.id===spec.value);
          for(const [j,k] of ['energy','context_turn','context_direct'].entries()){
            let tr=$('detail').rows[j];if(tr.cells[1].textContent!==choice[r.choices[k]]||tr.cells[2].textContent!==(r.goals[k]?'Goal reached':'Goal missed'))throw Error('Wrong actual branch');
            n++;
          }
        }
      }
    }return {domains:Object.keys(d),cohorts:g,checked_native_choices:n};})()""")


def transfer(c,url):
    c.go(url)
    return c.evaluate("""(async()=>{"""+PIXELS+"""
      let n=0,cells=0;
      for(const src of ['act','pi']){el('source').value=src;el('filter').value='all';choose();
        if(el('case').options.length!==90)throw Error('Incomplete transfer cohort');
        for(const r of data.cases){el('case').value=r.id;show();if(cards.length!==4)throw Error('Missing cross-trained policy');
          await Promise.all(cards.map(c=>c.img.decode()));
          let ix=0;for(const m of ['act','pi'])for(const mode of ['signed','direct']){
            const v=cur.films[m][cur.choices[m][src+'_'+mode]];if(v!==cards[ix++].f)throw Error('Incorrect physical alternative');
          }
          for(const t of [0,Math.floor(+el('tick').max/2),+el('tick').max]){el('tick').value=t;render();for(const c of cards){for(const y of [0,128]){
            const x=document.createElement('canvas');x.width=x.height=128;x.getContext('2d').drawImage(c.ctx.canvas,0,y,128,128,0,0,128,128);photo(x);cells++;}}}
          n++;
        }
      }
      return {starts:90,source_case_comparisons:n,real_camera_checks:cells};
    })()""")


def grid_cases(c,url):
    c.go(url)
    return c.evaluate("""(async()=>{"""+PIXELS+"""
      let n=0,portions=0;
      for(const r of d.cases){$('task').value=r.task;$('variant').value=r.mode;
        for(const k of d.grid){$('alternative').value='tick_'+k;show();
          if(cards.length!==4)throw Error('Missing real policy or alternative');
          await Promise.all(cards.map(v=>v.image.decode()));
          for(const t of [0,k,+$('tick').max]){$('tick').value=t;draw();for(const c of cards){
            for(const y of [0,128]) {const a=document.createElement('canvas');a.width=a.height=128;
              a.getContext('2d').drawImage(c.ctx.canvas,0,y,128,128,0,0,128,128);photo(a);portions++;}
            if(t>=c.f.steps&&!c.status.textContent.includes('ended'))throw Error('Missing real terminal status');
          }}n++;
        }
      }
      return {cases:d.cases.length,forced_choices:n,real_camera_checks:portions};
    })()""")


def regrasp(c,url,evidence):
    c.go(url)
    rows=evidence['rows']
    assert len(rows)==270 and len({(r['id'],r['arm']) for r in rows})==270
    for arm,expected in evidence['counts'].items():
        sample=[r for r in rows if r['arm']==arm]
        assert len(sample)==expected['n']==90
        assert sum(r['event'] is not None for r in sample)==expected['event']
        assert sum(r['event'] is not None and r['success'] for r in sample)==expected['event_with_goal']
    return c.evaluate("""(async()=>{"""+PIXELS+"""
      const events=[...document.querySelectorAll('figure img')];if(events.length!==8)throw Error('Missing physical event');
      let n=0;for(const im of events){await im.decode();const size=im.naturalHeight;
        if(im.naturalWidth!==2*size||![64,128].includes(size))throw Error('Unexpected camera montage');
        for(const x of [0,size]){const cv=document.createElement('canvas');cv.width=cv.height=size;
          cv.getContext('2d').drawImage(im,x,0,size,size,0,0,size,size);photo(cv);n++}}
      const videos=[...document.querySelectorAll('video')],durations=[];
      if(videos.length!==2)throw Error('Missing synchronized policies');
      for(const video of videos){
        const ready=(event)=>new Promise((resolve,reject)=>{const timer=setTimeout(()=>reject(Error('Video timed out: '+video.src)),8000);
          video.addEventListener(event,()=>{clearTimeout(timer);resolve()},{once:true});
          video.addEventListener('error',()=>{clearTimeout(timer);reject(Error('Video decode failed: '+video.src))},{once:true})});
        if(video.readyState<1)await ready('loadedmetadata');
        if(!(video.duration>0&&video.videoWidth>0))throw Error('Invalid video duration');
        const seek=ready('seeked');video.currentTime=video.duration/2;await seek;
        const cv=document.createElement('canvas');cv.width=video.videoWidth;cv.height=video.videoHeight;
        cv.getContext('2d').drawImage(video,0,0);photo(cv);durations.push(video.duration)
      }
      return {matched_physical_starts:90,verified_trajectory_events:270,measured_camera_views:n,synchronized_video_seconds:durations};
    })()""")


def geometry(c,url):
    c.go(url)
    return c.evaluate("""(async()=>{"""+PIXELS+"""
      let pairs=0,paths=0,ticks=0;
      for(const key of Object.keys(D.rows)){trial.value=key;trial.dispatchEvent(new Event('change'));
        for(const st of stage.options){stage.value=st.value;stage.dispatchEvent(new Event('change'));
          for(const fam of ['act_query','reference_retry']){family.value=fam;family.dispatchEvent(new Event('change'));
            const s=current(),g=s.families[fam];if([s.original,g.signed.xyz,g.direct.xyz].some(p=>p.length!==9||p.some(q=>q.length!==3||q.some(v=>!Number.isFinite(v)))))throw Error('Incomplete PCA trajectory');
            paths+=3;
            if(!$('#scores').textContent.includes(g.signed.ensemble.toFixed(3)))throw Error('Wrong gate readout');
            for(const t of [0,4,8]){time.value=t;time.dispatchEvent(new Event('input'));
              if(!$('#frame').textContent.includes('Native tick '+s.frames[t].tick+' '))throw Error('Incorrect camera tick');ticks++;
              await Promise.all([$('#front'),$('#wrist')].map(im=>im.decode()));
              for(const im of [$('#front'),$('#wrist')]){const cv=document.createElement('canvas');cv.width=im.naturalWidth;cv.height=im.naturalHeight;cv.getContext('2d').drawImage(im,0,0);photo(cv);}
              pairs++;
            }
          }
        }
      }
      return {cases:Object.keys(D.rows).length,projected_paths:paths,measured_camera_pairs:pairs,physical_tick_checks:ticks};
    })()""")


def check(study,archive=None):
    dst=study/'reader';qa=study/'qa';qa.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=qa) as extracted,TemporaryDirectory(dir='/dev/shm') as prof:
        if archive:
            with zipfile.ZipFile(archive) as z:
                members=z.namelist()
                assert len(members)==len(set(members)) and all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in members) and z.testzip() is None
                z.extractall(extracted)
            dst=Path(extracted)
        http=ThreadingHTTPServer(('127.0.0.1',0),partial(LocalHandler,directory=str(dst)))
        Thread(target=http.serve_forever,daemon=True).start()
        endpoint='http://127.0.0.1:'+str(http.server_port)+'/'
        try:
            with browser(Path(prof)) as c:
                c.go((dst/'index.html').as_uri());assert c.evaluate('window.RECOVERY.cases.length===90')
                c.go(endpoint);result=historic(c)
                assert result['cases']==90 and result['physical_stage_canvas_checks']==1620
                result['new_native_branches']=prospective(c);result['end_to_end_motors']=learned(c,study,dst)
                c.evaluate("$('subset').value='late_spoil';choose();$('view').value='wrist';loadTrial();Promise.all(cards.map(x=>x.im.decode())).then(()=>{draw();return true})")
                c.screenshot(qa/'wrist-retained-vs-retry.png')
                links=c.evaluate("[...document.querySelectorAll('a[href]')].map(x=>x.getAttribute('href'))")
                for name in links:
                    if not name.startswith('#'):assert (dst/name).is_file(),('Missing portable destination',name)
                picture=dst/'evidence/learned-motor-native.json'
                if picture.exists():
                    count=0
                    for example in read(picture)['cases']:
                        for frame in example['frames']:
                            native=study/'native/test/live'/(frame['policy']+'_'+example['seed']+'_fixed')/(example['id']+'.npz')
                            assert digest(native)==frame['archive']
                            count+=1
                    assert count==6 and 'evidence/learned-motor-native.pdf' in links
                    assert c.evaluate("""(async()=>{const im=document.querySelector('img[src="evidence/learned-motor-native.png"]');await im.decode();return im.naturalWidth>1500&&im.naturalHeight>800})()""")
                    result['verified_training_figure_sources']=count
                ledger=read(dst/'evidence/provenance.json')
                for key,entry in ledger.items():
                    entry_path=dst/'evidence'/entry['portable_path']
                    assert entry_path.is_file() and entry_path.stat().st_size==entry['bytes'] and digest(entry_path)==entry['sha256'],key
                result['verified_study_receipts']=len(ledger)
                result['supplementary']={k:extra(c,endpoint+k+'/index.html',study/k/'test' if k in ('coverage','coverage_seed22') else None) for k in ('mechanism','alignment','self-tracking','foundation-recovery','handoff','coverage','coverage_seed22') if k+'/index.html' in links}
                if 'coverage-teacher/index.html' in links:
                    folders={k:study/'coverage_teacher'/k for k in ('early','late')}
                    folders.update(ordinary=study/'coverage/test/carry',learned=study/'coverage/test/late_expanded')
                    result['supplementary']['coverage-teacher']=extra(c,endpoint+'coverage-teacher/index.html',folders)
                for name,count,arms in [('handoff',45,6),('coverage',54,4),('coverage_seed22',54,4),('coverage-teacher',54,4)]:
                    if name in result['supplementary']:
                        panel=result['supplementary'][name]
                        assert (panel['cases'],panel['arms'])==(count,arms),(name,panel)
                if 'coverage-comparison/index.html' in links:
                    folder=dst/'coverage-comparison';data=read(folder/'results.json')
                    c.go(endpoint+'coverage-comparison/index.html')
                    local_links=c.evaluate("""[...document.querySelectorAll('a')].map(e=>e.getAttribute('href'))""")
                    for link in local_links:assert (folder/link).resolve().is_file(),link
                    rows=c.evaluate("""[...document.querySelectorAll('table')].map(t=>[...t.rows].slice(1).map(r=>[...r.cells].map(c=>c.textContent)))""")
                    with_teacher='../coverage-teacher/index.html' in local_links
                    assert len(rows)==(3 if with_teacher else 2) and len(rows[1])==6
                    policies=[p for group in data['policies'].values() for p in group.values()]
                    expected=sorted([v['goal'] for v in p.values()] for p in policies)
                    actual=sorted([int(cell.split()[0]) for cell in row[2:]] for row in rows[1])
                    assert actual==expected
                    if with_teacher:
                        teacher=read(study/'coverage_teacher/summary.json')['panels']
                        shown=sorted([int(cell) for cell in row[1:]] for row in rows[2])
                        wanted=sorted([p[k] for k in ('n','ordinary','early','late')] for p in teacher.values())
                        assert shown==wanted
                    result['replicated_teaching']=dict(seeds=list(data['policies']),verified_policy_schedules=sum(map(len,actual)),camera_viewers=2)
                result['enriched_geometry']={k:geometry(c,endpoint+k+'/index.html') for k in ('turns-source','turns-test') if k+'/index.html' in links}
                if 'phase-grid/index.html' in links:result['phase_grid']=grid_cases(c,endpoint+'phase-grid/index.html')
                if 'regrasp/index.html' in links:result['observed_regrasp']=regrasp(c,endpoint+'regrasp/index.html',read(dst/'regrasp/cases.json'))
                if 'transfer/index.html' in links:result['cross_motor']=transfer(c,endpoint+'transfer/index.html')
                if 'curvature/index.html' in links:result['full_vector_readouts']=all_directions(c,endpoint+'curvature/index.html')
                if 'visibility/index.html' in links:result['grasp_visibility']=visibility(c,endpoint+'visibility/index.html')
                if 'persistent-option/index.html' in links:result['persistent_option']=persistent(c,endpoint+'persistent-option/index.html')
                if 'same-actuator/index.html' in links:
                    result['same_actuator']=same_motor(c,endpoint+'same-actuator/index.html')
                    for target in result['same_actuator']['local_evidence_links']:assert (dst/'same-actuator'/target).is_file(),target
                rrd=dst/'self-tracking/self-tracking.rrd'
                if rrd.exists():
                    assert 'self-tracking/self-tracking.rrd' in links and rrd.stat().st_size>1000
                    result['rerun_sha256']=digest(rrd)
                integrated=dst/'rollouts/integrated-policy.rrd'
                if integrated.exists():
                    provenance=read(dst/'rollouts/integrated-policy.json')
                    assert 'rollouts/integrated-policy.rrd' in links and 'rollouts/integrated-policy.json' in links
                    assert len(provenance['cases'])==3 and len({r['case'] for r in provenance['cases']})==3 and digest(integrated)==provenance['artifact_sha']
                    for row in provenance['cases']:
                        for policy,v in row['files'].items():
                            src=(study/'native/test/sealed'/(row['case']+'_carry.npz') if policy=='carry' else study/'native/intent/test'/policy/(row['case']+'.npz'))
                            assert digest(src)==v['sha']
                    result['integrated_rerun']=dict(sha256=provenance['artifact_sha'],physical_starts=3,verified_source_trajectories=9)
                widths=[]
                for width in (390,768):
                    c.command('Emulation.setDeviceMetricsOverride',dict(width=width,height=844,deviceScaleFactor=1,mobile=True))
                    c.go(endpoint)
                    assert c.evaluate('document.documentElement.scrollWidth')==width
                    assert c.evaluate("""[...document.querySelectorAll('select,input,figure,section')].every(x=>x.getBoundingClientRect().right<=document.documentElement.clientWidth+1)""")
                    widths.append(width)
                result['validated_mobile_widths']=widths
                assert not c.errors and not c.http_failures,(c.errors,c.http_failures)
                assert not any(u.startswith(('http:','https:')) and not u.startswith(endpoint) for u in c.requests)
        finally:http.shutdown();http.server_close()
    receipt=dict(**result,zip_sha256=digest(archive) if archive else None,direct_file=True,external_requests=0,missing_assets=0,browser_errors=0)
    save(qa/'verified.json',receipt);print(receipt)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('study',type=Path);p.add_argument('--archive',type=Path);a=p.parse_args();check(a.study,a.archive)
