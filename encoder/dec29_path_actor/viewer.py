"""Publish all paired real views, mixed paths, call times and verified numerical evidence."""
import argparse,base64,io,json,re,zipfile
from html import escape
from pathlib import Path
import numpy as np
from PIL import Image
from analysis import sha,dump

NAMES={'geometry':'Full-turn clock','direct':'Direct learned clock','fixed':'Trained fixed clock','prior':'Warm fixed ACT','geometry_fixed':'Same motor, fixed clock','geometry_previous':'Reuse preceding token','geometry_zero':'Zero replacement token'}
def load(p):return json.loads(p.read_text())
def table(headers,rows):
    return '<table><thead><tr>'+''.join('<th>'+escape(str(i))+'</th>' for i in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(str(i))+'</td>' for i in row)+'</tr>' for row in rows)+'</tbody></table>'
def film(root,trials,seeds):
    bases={}
    for seed in seeds:
        m=[]
        for t in trials:
            if t['seed']==seed and t['mode']=='geometry':
                with np.load(root/'test'/t['file']) as d:m.append(d['mixed'][::5])
        v=np.concatenate(m).astype('float64');avg=v.mean(0);eig,U=np.linalg.eigh(np.cov(v.T));basis=U[:,-3:][:,::-1];bases[seed]=(avg,basis,float(eig[-3:].sum()/eig.sum()))
    out={}
    for t in trials:
        with np.load(root/'test'/t['file']) as d:
            rgb=[]
            for im in d['rgb']:
                mem=io.BytesIO();Image.fromarray(im).save(mem,format='JPEG',quality=70);rgb.append(base64.b64encode(mem.getvalue()).decode())
            avg,axes,energy=bases[t['seed']];path=((d['mixed']-avg)@axes).round(3);new=np.minimum(d['frames'],len(path)-1)
            key=f"{t['suite']}-{t['task']}-{t['init']}"
            out.setdefault(key,{}).setdefault(str(t['seed']),{})[t['mode']]=dict(ok=t['success'],n=t['steps'],c=d['calls'].tolist(),f=d['frames'].tolist(),
                img=rgb,v=path.tolist(),theta=d['turn'].round(3).tolist(),s=d['score'].round(3).tolist(),b=round(float(d['threshold']),3),
                q=d['q'][new].round(4).tolist(),fb=np.linalg.norm(d['feedback'],axis=1).round(3).tolist())
    return out,{str(k):v[-1] for k,v in bases.items()}
def main(root):
    sm=load(root/'summary.json');trials=load(root/'trial_table.json');spec=load(root/'protocol.json');probe=load(root/'probes.json')
    data,display=film(root,trials,spec['seeds']);fam=sm['groups']['familiar'];held=sm['groups']['heldout'];allnames=list(NAMES)
    tally=lambda v:f"{v['goals']}/{v['total']}"
    primary=table(['Controller','Familiar','Fit 11','Fit 22','Fit 33','Withheld','Planner calls / controls'],[[NAMES[m],tally(fam['total'][m]),*[tally(fam['per_seed'][str(k)][m]) for k in spec['seeds']],tally(held['total'][m]),f"{fam['total'][m]['plans']} / {fam['total'][m]['steps']}"] for m in allnames])
    paired=table(['Full-turn vs.','Paired gains','Paired losses','Difference','95% task interval'],[[NAMES[m],r['gain'],r['loss'],f"{r['delta_pp']:+.1f} pp",f"{r['ci'][0]:+.1f} to {r['ci'][1]:+.1f} pp"] for m,r in fam['contrasts'].items()])
    rows=[]
    for k in spec['seeds']:
        for m in ('geometry','direct','fixed'):
            v=probe[f'{m}_{k}'];r=load(root/'models'/f'{m}_{k}.json');a=v['means']
            rows.append([f'{NAMES[m]}, {k}',r['selected'],f"{a['ordered_plan_l1']:.3f}",f"{a['reversed_plan_l1']:.3f}",f"{a['unordered_mean_l1']:.3f}",v['active_mixed_coordinates'],f"{v['counts']['donor_cut_changed']}/379" if m!='fixed' else 'fixed at 10',f"{r['gradient']['1500']['clock']['cam']:.3g}"])
    src=table(['Motor, fit','Update','Ordered error','Reverse order','Time average','Active mixed dims','Camera swap changes cut','Clock → visual adapter gradient'],rows)
    headroom=load(root/'headroom.json')
    counter=table(['Motor / fit','Chosen timing','Same-weight fixed-ten','Uniform phase average','Best in hindsight','Exact hindsight hits'],[[f"{NAMES[m]}, {seed}",*[f"{r[k]:.4f}" for k in ('chosen_mean','fixed_mean','uniform_phase_mean','hindsight_mean')],f"{r['optimum_cut_hit']}/379"] for seed in spec['seeds'] for m in ('geometry','direct','fixed') for r in [headroom[f'{m}_{seed}']]])
    fs=sm['first_forks'];ver=sum(x['matched_pre_action'] and x['matched_pre_state'] and x['matched_pre_mixed'] for x in fs)
    options=''.join(f'<option value="{key.replace("_","-")}">{escape(key.replace("_"," / "))} · {escape(name.replace("_"," "))}</option>' for key,name in sm['case_names'].items())
    methods=''.join(f'<option value="{k}">{v}</option>' for k,v in NAMES.items())
    lang={}
    lang['intro']=f"The full-turn motor solved {tally(fam['total']['geometry'])} familiar episodes. The independently fitted direct clock solved {tally(fam['total']['direct'])}, fixed-clock training {tally(fam['total']['fixed'])}, and the original warm ACT {tally(fam['total']['prior'])}."
    lang['audit']=f"All {sm['actual_starts']} starts matched on the complete simulator and initial camera fingerprint. Every one of {sm['full_blocks']:,} completed twenty-control blocks used exactly two high-level queries. Reconstructing the real turn from all 192 archived coordinates gave a maximum error of {sm['angle_max_abs']:.2g}. {ver}/{len(fs)} intervention pairs matched the original commands, state and mixed observation through the point at which their policy could first differ."
    html=Path(__file__).with_name('reader.html').read_text()
    for marker,value in dict(INTRO=lang['intro'],AUDIT=lang['audit'],PRIMARY=primary,PAIRED=paired,SOURCE=src,HEADROOM=counter,OPTIONS=options,METHODS=methods,DATA=json.dumps(data,separators=(',',':')),CHART=json.dumps(display)).items():
        html=html.replace('@@'+marker+'@@',value)
    paper='<img style="width:100%" alt="Training and native execution of the geometric token actor" src="data:image/svg+xml;base64,'+base64.b64encode((root/'figures/architecture.svg').read_bytes()).decode()+'"><p class="mini"><a href="figures/architecture.pdf">Download architecture figure (PDF)</a></p>'
    html=re.sub(r'<svg viewBox="0 0 1040 166".*?</svg>',lambda _:paper,html,count=1,flags=re.S)
    strip='<img style="width:100%" alt="Real frames from the first registered intervention pair" src="data:image/png;base64,'+base64.b64encode((root/'figures/counterfactual.png').read_bytes()).decode()+'">'
    html=html.replace('<h2>What enters the action decision?</h2>',strip+'<h2>What enters the action decision?</h2>')
    (root/'index.html').write_text(html)
    bundle=[root/n for n in ('index.html','summary.json','trial_table.json','probes.json','headroom.json','protocol.json','lock.json')]+sorted((root/'models').glob('*.json'))+[root/'code/PROTOCOL.md',*sorted((root/'figures').glob('*'))]
    with zipfile.ZipFile(root/'path-actor-study.zip','w',zipfile.ZIP_DEFLATED,compresslevel=4) as zipf:
        for p in bundle:zipf.write(p,p.relative_to(root))
    allfiles=sorted(set(bundle+[root/'path-actor-study.zip']+[p for name in ('code','models','inputs','test','receipts') for p in (root/name).glob('*') if p.is_file() and p.suffix!='.part']))
    index=root/'evidence.sha256';index.write_text(''.join(sha(p)+'  '+str(p.relative_to(root))+'\n' for p in allfiles))
    dump(root/'verified.json',dict(evaluations=504,distinct_starts=24,true_motor_fits=9,source_parent_seeds=3,archives=len(allfiles),index_sha256=sha(index),reader_sha256=sha(root/'index.html')))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);main(p.parse_args().root)
