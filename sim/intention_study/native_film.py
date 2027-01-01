"""Generate an offline scrubber from synchronized stereo images in the verified native records."""
from pathlib import Path
import html,json,time
import numpy as np
from PIL import Image
from native_roster import H
from native_check import first_reacquisition
from native_mirror import save,sha


def segments(active):
    active=np.r_[False,np.asarray(active,dtype=bool),False].astype(int)
    return np.stack((np.where(np.diff(active)==1)[0],np.where(np.diff(active)==-1)[0]-1),axis=1).tolist()


def target_events(z):
    records=[]
    for j in z['targets'].astype(int):
        hit=z['grasp'][:,j].astype(bool)
        lift=hit&(z['rise'][:,j]>=.025)
        grips=segments(hit);lifts=segments(lift)
        recovery=first_reacquisition(hit,z['rise'][:,j])
        records.append(dict(name=str(z['objects'][j]),grasp=grips,lift=lifts,reacquired_at=recovery))
    return records


def film(path,asset,out):
    with np.load(path) as z:
        ticks=z['frame_ticks']
        h,w=64,64
        if not asset.is_file():
            pairs=z['frames'];n,h,w=pairs.shape[0],pairs.shape[2],pairs.shape[3];tile=Image.new('RGB',(8*2*w,((n+7)//8)*h))
            for i,pair in enumerate(pairs):tile.paste(Image.fromarray(np.concatenate(pair,axis=1)),((i%8)*2*w,(i//8)*h))
            asset.parent.mkdir(exist_ok=True,parents=True);tmp=asset.with_suffix('.tmp');tile.save(tmp,format='WEBP',method=1,quality=75);tmp.replace(asset)
        return dict(frames=ticks.tolist(),w=2*w,h=h,steps=int(z['steps']),goal=bool(z['goal']),calls=z['launch'].tolist(),override=int(z['override_tick']),image=str(asset.relative_to(out)),instruction=str(z['instruction']),physics=str(z['initial'][0]),trajectory_sha=sha(path),target_tracks=target_events(z),target_version=2)

HTML='''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Native intention study</title><style>body{font:16px system-ui,sans-serif;max-width:1060px;padding:1rem;margin:auto;background:#fcfbf6;color:#1b2929}h1{font-size:2rem;margin:.8rem 0}nav,section{display:flex;align-items:center;gap:1rem;flex-wrap:wrap}select,button{font:inherit;padding:.35rem}input{width:min(65vw,650px)}article{border-top:1px solid #adbdba;display:grid;grid-template-columns:1.15fr 2fr 1fr;gap:1rem;padding:.6rem;align-items:center}canvas{display:block;width:100%;max-width:400px;image-rendering:pixelated}small{display:block;color:#435b5b}@media(max-width:570px){article{grid-template-columns:1fr 1fr}article b{grid-column:1/-1}}</style><h1>Native intention study</h1><p>Every row shows the actual exterior and wrist cameras from one physical rollout. Select a common start and compare the policies on the same native control clock.</p><nav><label>Case <select id="sel"></select></label><label>Comparison <select id="panel"></select></label></nav><h2 id="instruction"></h2><section><button id="play">Play</button><label>Control <output id="now"></output> <input type="range" id="scrub" min="0" step="1"></label></section><p id="description"></p><div id="rows"></div><script>const D=__DATA__,P=__PANELS__;const E=k=>document.getElementById(k),sel=E('sel'),panel=E('panel'),s=E('scrub');let timer=null,rows=[];Object.keys(D).forEach(k=>{let o=new Option(k,k);sel.add(o)});Object.keys(P).forEach(k=>panel.add(new Option(k,k)));function stop(){if(timer)clearInterval(timer);timer=null;E('play').textContent='Play'}function refresh(){stop();rows=[];E('rows').replaceChildren();const all=D[sel.value],tags=P[panel.value].tags;E('description').textContent=P[panel.value].text;for(const tag of tags){if(!all[tag])continue;let r=all[tag],a=document.createElement('article'),b=document.createElement('b'),c=document.createElement('canvas'),z=document.createElement('div'),x=document.createElement('small');b.textContent=tag.replaceAll('_',' ');c.width=r.w;c.height=r.h;z.textContent=(r.goal?'Goal reached':'Goal missed')+' · '+r.steps+' controls · '+r.calls.length+' queries';z.append(x);a.append(b,c,z);E('rows').append(a);const im=new Image();im.onload=draw;rows.push([r,c,x,im]);im.src=r.image;E('instruction').textContent=r.instruction;}if(!rows.length)E('instruction').textContent='Awaiting verified recordings for this comparison';s.max=Math.max(...rows.map(x=>x[0].steps),0);s.value=panel.value.includes('75')?67:(panel.value.includes('15')?7:0);draw()}function draw(){let t=+s.value;E('now').textContent=t;for(const [r,c,x,im] of rows){if(!im.complete||!im.naturalWidth)continue;let i=0;while(i+1<r.frames.length&&r.frames[i+1]<=t)i++;c.getContext('2d').drawImage(im,(i%8)*r.w,Math.floor(i/8)*r.h,r.w,r.h,0,0,r.w,r.h);let prev=r.calls.filter(k=>k<=t).at(-1);const parts=[];for(const o of r.target_tracks){let had=o.grasp.some(v=>v[0]<=t),up=o.lift.some(v=>v[0]<=t),recovered=o.reacquired_at!==null&&o.reacquired_at<=t;parts.push(o.name+' · '+(recovered?'reacquired after lift':up?'held lift observed':had?'grasp observed':'no bilateral grasp yet'))}x.textContent='Image '+r.frames[i]+' · last query '+prev+(r.override>=0&&t>=r.override&&r.override<r.steps?' · intervention '+r.override:'')+(t>=r.steps?' · terminal':'')+' | '+(parts.length?parts.join(' | '):'no free on/in target for this metric')}}sel.onchange=panel.onchange=refresh;s.oninput=draw;E('play').onclick=()=>{if(timer){stop();return}E('play').textContent='Pause';timer=setInterval(()=>{if(+s.value>=+s.max){stop();return}s.value=Math.min(+s.max,+s.value+2);draw()},100)};refresh()</script>'''

def main(prior_only=False,confirmation=False):
    n=H/'native';out=n/'reader';out.mkdir(exist_ok=True);cases=json.loads((n/'roster.json').read_text())['nominal'];panels={'Main comparison, seed 11':dict(tags=['warm_fixed_11_9600']+[f'{k}_11_5400_{s}' for s in ('fixed','geometry') for k in ('command','intention')],text='The four fitted modes share exactly the same action weights. A complete 20-control block pays for two queries. The warm reference runs its original public policy code. Acquisition uses true bilateral grasp of a goal object. A held lift must reach 25 mm above reset; reacquisition requires a prior held lift, four fully released controls and two renewed grasp controls.'),'Swap at control 15':dict(tags=['intention_11_5400_fixed']+[f'swap_{k}_t15' for k in ('sham','previous','zero')],text='At control 15, the current or prior source code is inserted with age 5. The next ordinary query occurs at 20. The physical action prefix is replayed from the actual same-start baseline.'),'Swap at control 75':dict(tags=['intention_11_5400_fixed']+[f'swap_{k}_t75' for k in ('sham','previous','zero')],text='At control 75 the t60 intention may replace the t70 intention. The ordinary query at t80 remains scheduled. If the episode ended sooner the scheduled intervention was never exercised.'),'Frame vs chunk weighting, seed 11':dict(tags=['intention_11_5400_geometry','weight_frame_11_5400_pinned','weight_chunk_11_5400_pinned'],text='The two weighting policies execute the same per-start teacher calendar. A teacher block that ended before its second launch defaults to phase 10.'),'Independent direct decoder':dict(tags=[f'direct_{k}_11_selected_{s}' for s in ('fixed','geometry') for k in ('command','intention')],text='Two separately fitted motor decoders share a source-selected training budget. Each control is computed by the direct decoder without adding a cached command.'),'Terminal reward vs imitation, seed 11':dict(tags=['return_prior','return_pg_11','return_bc_11'],text='All three policies use fixed-ten timing. Only source whole-episode terminal outcomes train the policy-gradient issuer. The BC control has matched update counts and unchanged executor.')}
    if prior_only or confirmation:
        cohort='no_prior_confirmation' if confirmation else 'no_prior';prefix='confirm' if confirmation else 'prior'
        case_packet=json.loads((n/cohort/'roster.json').read_text())
        cases=case_packet['cases'];out=n/cohort/'reader';out.mkdir(exist_ok=True)
        panels={'Input history, seed '+str(seed):dict(tags=[f'{prefix}_{mode}_{seed}_1800' for mode in ('normal','removed')],text='Both actors receive the same two cameras, live robot state and fixed10 opportunities. In the removed condition all seven previous-command inputs are set to zero by the trained observer. This separately registered cohort uses new study placements.') for seed in (11,22,33)}
    tags=set(k for panel in panels.values() for k in panel['tags']);metadata={c['id']:{} for c in cases};last=-1
    while True:
        for tag in sorted(tags):
            for q in (n/'audit'/tag).glob('*.json'):
                cid=q.stem
                if tag in metadata[cid]:continue
                meta=out/'metadata'/tag/(cid+'.json');asset=out/'frames'/tag/(cid+'.webp');p=n/'trials'/tag/(cid+'.npz')
                record=json.loads(meta.read_text()) if meta.exists() and asset.exists() else {}
                if record.get('target_version')!=2:record=film(p,asset,out);save(meta,record)
                metadata[cid][tag]=record
        count=sum(map(len,metadata.values()))
        if count!=last:
            page=HTML.replace('<nav>',('<p><a href="../../reader/cases.html">Verified outcomes and costs by initial state</a></p>' if prior_only or confirmation else '<p><a href="cases.html">Verified outcomes and costs by initial state</a> · <a href="../no_prior/reader/index.html">Prior-input pilot</a> · <a href="../no_prior_confirmation/reader/index.html">Independent 32-instruction confirmation</a></p>')+'<nav>').replace('__DATA__',json.dumps(metadata,separators=(',',':')).replace('</','<\\/')).replace('__PANELS__',json.dumps(panels));tmp=out/'index.part';tmp.write_text(page);tmp.replace(out/'index.html');last=count
        if count==len(tags)*len(cases):save(out/'verified.json',dict(physical_tapes=count,case_count=len(cases),named_target_events=True,html_sha256=sha(out/'index.html'),actual_stereo_images=True));return
        time.sleep(20)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--prior-only',action='store_true');parser.add_argument('--confirmation',action='store_true');args=parser.parse_args();main(args.prior_only,args.confirmation)
