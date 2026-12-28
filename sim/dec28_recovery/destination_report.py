"""Summarize paired visual-goal native transfer and show the supplied reference images."""
from pathlib import Path
import json,sys
import numpy as np
from PIL import Image,ImageDraw
from mechanism_panel import font
def main(root):
    out=root/'destination';paths=sorted((out/'test').glob('*.json'));assert len(paths)==32
    rows=[]
    for p in paths:
        r=json.loads(p.read_text());ds={a['destination']:a for a in r['destinations']}
        for target in [0,1]:
            a=ds[target];v=a['on_plates'];rows.append(dict(id=p.stem,group=r['group'],rep=r['rep'],mug=r['mug'],destination=target,side=(r['group']+r['rep'])%2^target,
                query_sha=a['goal_image_sha'],correct=int(v[target]),wrong=int(v[1-target]),swapped_correct=int(ds[1-target]['on_plates'][target]),constant_alpha=int(ds[0]['on_plates'][target]),abstained=int(a.get('decision_status')=='abstained'),errors=a['estimate_error_mm']))
    categories={'all':rows}
    for key in ['mug','side','destination','group']:
        for v in set(r[key]for r in rows):categories[f'{key}_{v}']=[r for r in rows if r[key]==v]
    summ={k:dict(n=len(v),correct=sum(a['correct']for a in v),abstained=sum(a['abstained']for a in v),wrong_plate=sum(a['wrong']for a in v),swapped_cue_correct=sum(a['swapped_correct']for a in v),constant_alpha=sum(a['constant_alpha']for a in v),median_query_error_mm=(np.median([a['errors']for a in v if len(a['errors'])],axis=0).tolist() if any(len(a['errors'])for a in v)else []))for k,v in categories.items()}
    rng=np.random.default_rng(782);rr=rng.integers(0,8,(10000,8));delta=np.array([(summ['group_'+str(g)]['correct']-summ['group_'+str(g)]['constant_alpha'])/8 for g in range(8)])
    (out/'results.json').write_text(json.dumps(dict(summary=summ,paired_vs_default_delta_95=np.quantile(delta[rr].mean(1),[.025,.975]).tolist(),rows=rows),indent=2))
    with np.load(out/'reference_v2.npz')as f:refs=[f['alpha'].copy(),f['beta'].copy()]
    imp=Image.new('RGB',(1450,802),'#f7f8f3');d=ImageDraw.Draw(imp);ink='#193a31'
    d.text((32,21),'One frozen motor, two requested destinations',font=font(42,True),fill=ink)
    d.text((34,82),f"Image-matched goal: {summ['all']['correct']}/64 placements. Always use the blue exemplar: {summ['all']['constant_alpha']}/64.",font=font(23),fill=ink)
    chosen=next((p for p in paths if all(v['on_plates'][v['destination']] for v in json.loads(p.read_text())['destinations'])),paths[0])
    for g in [0,1]:
        r=json.loads(chosen.read_text());a=r['destinations'][g];y=170+g*275
        label=['Blue reference','Gold reference'][g];d.text((30,y),label,font=font(24,True),fill=ink);imp.paste(Image.fromarray(refs[g]).resize((146,146),Image.Resampling.NEAREST),(39,y+51))
        with np.load(out/'test'/(chosen.stem+f'_d{g}.npz'))as f:
            t=f['rgb'];indices=[0,3,7,11,len(t)-1]
            for j,i in enumerate(indices):
                x=268+j*229;imp.paste(Image.fromarray(t[i]).resize((178,178),Image.Resampling.NEAREST),(x,y+19));d.text((x,y+202),'start'if i==0 else 'terminal'if i==len(t)-1 else f't = {i*16}',font=font(18),fill=ink)
        d.text((30,y+211),'Placed'if a['on_plates'][g]else 'Missed',font=font(20,True),fill=ink)
    d.text((32,748),'Same physical start and instructed mug; only the exemplar changes. Goal crops were recorded separately on development layout 8.',font=font(18),fill=ink)
    imp.save(out/'visual_goal_native.png')
    print(summ['all'])
if __name__=='__main__':main(Path(sys.argv[1]))
