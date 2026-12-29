"""Create a local synchronized replay of every source and held-out instruction deployment."""
from pathlib import Path
import argparse,json,math,shutil
import numpy as np
from PIL import Image
from design import write

def publish(root,n):
    panel=root/f'seed_panel_{n}'
    rows=json.loads((panel/'rows.json').read_text());stats=json.loads((panel/'scores.json').read_text())
    view=panel/'viewer';assets=view/'frames';assets.mkdir(exist_ok=True,parents=True)
    entries=[]
    for r in rows:
        key=Path(r['relpath']);name=f"f{r['fold']}_{r['arm']}_{r['seed']}_{key.stem}.webp";dst=assets/name
        with np.load(root/key) as f:
            film=f['rgb'];times=f['frames'].tolist();cut=f['launch'].tolist();first=film.shape[1];cols=6
            if not dst.is_file():
                sheet=Image.new('RGB',(film.shape[2]*cols,first*math.ceil(len(film)/cols)))
                for i,img in enumerate(film):sheet.paste(Image.fromarray(img),(i%cols*film.shape[2],i//cols*first))
                sheet.save(dst,quality=84,method=3)
        entries.append(dict(**{k:r[k] for k in ('suite','task','instruction','seed','fold','exposure','arm','success','lift','has_subject','steps','calls')},
                            camera='frames/'+name,w=int(film.shape[2]),h=int(first),ticks=times,launches=cut))
    source=Path(__file__).with_name('reader.html').read_text()
    values={'rows':entries,'scores':stats}
    (view/'index.html').write_text(source.replace('/*SCIENTIFIC_PAYLOAD*/null',json.dumps(values,separators=(',',':')).replace('<','\\u003c')))
    write(view/'checks.json',dict(rollouts=len(entries),image_atlases=len(list(assets.glob('*.webp'))),native_times=sorted({min(v['ticks']) for v in entries}),seeds=stats['seeds']))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--seeds',type=int,default=2);a=p.parse_args();publish(a.root,a.seeds)
