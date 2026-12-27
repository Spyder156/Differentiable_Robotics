"""Build a portable scientific viewer from archived recordings and locked predictions."""
import argparse,base64,io,json
from pathlib import Path
import numpy as np
from PIL import Image
from summarize import display_groups


def jpeg(x):
    b=io.BytesIO();Image.fromarray(x).save(b,format='JPEG',quality=91);return base64.b64encode(b.getvalue()).decode()


def run(root):
    summary=display_groups(root);example=json.loads((root/'example.json').read_text())
    names=[f'fresh_{suite}_0_23' for suite in ['spatial','object','goal','10']]
    native={}
    for k in names:
        with np.load(root/'physical/episodes'/(k+'.npz')) as f:native[k]=[jpeg(f['history'][-1])]+[jpeg(f[arm][-1]) for arm in ('hold','close','translate')]
    world={}
    for label,key in [('DINO world (seed 11)','fixed_raw_11'),('INERTIA world (seed 11)','fixed_inertia_11'),('Guarded prediction (seed 11)','guard_small_prediction_11'),('Guarded straight (seed 11)','guard_small_straight_11'),('Spatial transport (seed 11)','transport_transport_11'),('Pixel straight (seed 11)','pixel_lastblock_straight_11')]:
        p=root/'assay'/(key+'.json')
        if p.exists():world[label]={r['name']:r for r in json.loads(p.read_text())['scenes'] if r['name'] in names}
    comp=None
    if (root/'composition/results.json').exists():
        d=json.loads((root/'composition/results.json').read_text())['results'];comp={k:np.mean([r['distinct_commands']['model'] for seed in [11,22,33] for r in d[f'{k}_{seed}']],axis=0).tolist() for k in ['demo_only','factual','unpaired','paired']}
    control_file=root/'nonvisual_controls.json'
    controls=json.loads(control_file.read_text()) if control_file.exists() else None
    figures={}
    for label,name in [('Camera trajectories','heldout_trajectory'),('Physical readout and planning','physical_readout_vs_planning'),('Whitening changes geometry','whitening_changes_geometry')]:
        pdf=root/(name+'.pdf')
        if pdf.exists():figures[label]=dict(filename=pdf.name,data=base64.b64encode(pdf.read_bytes()).decode())
    packed=dict(episode=example,native=native,viewWorlds=world,summary=summary,comp=comp,controls=controls,figures=figures)
    html=Path(__file__).with_name('viewer.html').read_text().replace('PACKET',json.dumps(packed,separators=(',',':')).replace('</','<\\/'))
    tmp=root/'index.partial';tmp.write_text(html);tmp.replace(root/'index.html');print(root/'index.html',len(html))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)

