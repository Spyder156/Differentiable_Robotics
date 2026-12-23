"""Build the portable walkthrough from archived data. Usage: python build.py HDD_ROOT"""
import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from figures import architecture, episode_plate, local_plate, mixer_plate, save_figure

ROOT = Path(sys.argv[1])
DEST = ROOT / 'walkthrough'
INPUT = DEST / 'inputs'
DATA = ROOT / 'data/libero_subset'


def pictures(images, size=224):
    out = []
    for im in images:
        im = Image.fromarray(im) if isinstance(im, np.ndarray) else im
        im = im.convert('RGB')
        im.thumbnail((size, size))
        buf = io.BytesIO()
        im.save(buf, 'WEBP', quality=77, method=3)
        out.append('data:image/webp;base64,' + base64.b64encode(buf.getvalue()).decode())
    return out


def values(x):
    return np.round(x.astype('float64'), 4).tolist()


def projection(x, target=None):
    # Fit on observations. Apply that exact basis and scale to predicted endpoints.
    x = x.astype('float64')
    mean = x.mean(0)
    xc = x - mean
    eig, u = np.linalg.eigh(xc @ xc.T)
    basis = xc.T @ (u[:, -3:][:, ::-1] / np.sqrt(eig[-3:][::-1]))
    path = xc @ basis
    end = None if target is None else (target-mean) @ basis
    scale = max(np.abs(path).max(), 0 if end is None else np.abs(end).max(), 1e-10)
    result = dict(path=values(path/scale), variance=round(float(100*eig[-3:].sum()/eig.sum()),1))
    if end is not None:
        result['target'] = values(end/scale)
    return result


def demo_images(ep):
    rows = pq.read_table(DATA/f'data/chunk-000/episode_{ep:06d}.parquet', columns=['image'])['image'].to_pylist()
    return [Image.open(io.BytesIO(r['bytes'])).copy() for r in rows]


def replay(filename):
    f = ROOT/'recordings/own_stack/fullrec_rec_lang_turns'/filename
    with np.load(f) as e:
        n = len(e['img'])
        assert all(len(e[k]) == n for k in ['feat','wrist','z','zend','state','move','action'])
        xyz = e['state'][:,:3]
        hand = xyz - (xyz.max(0)+xyz.min(0))/2
        return dict(source=f.name,task=str(e['task']),success=bool(e['success']),n=n,
                    camera=pictures(e['img']), wrist=pictures(e['wrist'],160),
                    A=projection(e['feat']), B=projection(e['z'], e['zend']),
                    hand=dict(path=values(hand / max(1e-10, abs(hand).max()))),
                    move=e['move'].tolist(), action=values(e['action']),
                    remaining=values(np.linalg.norm(e['zend'].astype(float)-e['z'],axis=1)))


def build():
    tasks = {r['task_index']:r['task'] for r in map(json.loads,(DATA/'meta/tasks.jsonl').read_text().splitlines())}
    result = dict(replays=[replay('goal_t1_init0.npz'),replay('spatial_t0_init0.npz')])
    with np.load(ROOT/'data/heldout_feats_v1b/episode_000000.npz') as f, np.load(INPUT/'inertia_v1c_ep0.npz') as i:
        x = f['frozen'].astype('float32')
        assert np.allclose(f['actions'], i['actions']) and int(i['episode_index'])==0
        smooth = x.copy()
        for j in range(1,len(x)):
            smooth[j] = .25*x[j]+.75*smooth[j-1]
        images = demo_images(0)
        frames = pictures(images,176)
        folder = DEST / 'figures'
        plates = {
            'architecture': save_figure(architecture(images),folder,'architecture'),
            'episode': save_figure(episode_plate(images,x,smooth),folder,'episode'),
            'local': save_figure(local_plate(images,[x,smooth,i['trained']]),folder,'local'),
        }
        first = result['replays'][0]
        replay_images = [Image.open(io.BytesIO(base64.b64decode(src.split(',',1)[1]))) for src in first['camera']]
        plates['mixer'] = save_figure(mixer_plate(first,replay_images),folder,'mixer')
        assert len(frames)==len(x)
        result['demo'] = dict(task=tasks[0],camera=frames,raw=projection(x),smooth=projection(smooth),inertia=projection(i['trained']))
    forecasts = json.loads((INPUT/'forecasts.json').read_text())
    assert forecasts['episode']==0 and np.shape(forecasts['plans'])==(len(frames),10,3)
    result['forecasts'] = dict(plans=values(np.array(forecasts['plans'])), demonstrated=values(np.array(forecasts['demonstrated'])))
    result['controls'] = {}
    for mode in ['normal','zero','fresh','blend']:
        with np.load(INPUT/f'intent_{mode}_spatial_t0_ep0.npz') as z:
            result['controls'][mode]=dict(camera=pictures(z['frames']),success=bool(z['success']),steps=len(z['actions']))
            assert len(z['frames'])==(len(z['actions'])+3)//4
    rows = json.loads((ROOT/'one_cut/pilot_20261223/unseen.json').read_text())
    r = next(r for r in rows if r['episode']==268 and r['kind']=='event')
    result['window'] = {**r, 'camera':pictures(demo_images(268)[r['start']:r['start']+32]),'instruction':tasks[r['task']]}
    metrics=json.loads((ROOT/'intent_probe/grasp.json').read_text())
    # Pick three different objects, closest to their object's median fine-change ratio.
    pairs=metrics['INERTIA']['pairs']
    result['grasps']=[]
    for obj in ['akita_black_bowl_1','milk_1','cream_cheese_1']:
        group=sorted([r for r in pairs if r['object']==obj and r['offset_over_jitter'] is not None],key=lambda r:r['offset_over_jitter'])
        if not group:
            continue
        r=group[len(group)//2]
        with np.load(ROOT/'intent_probe/pairs_extra'/f"{r['id']}.npz") as z:
            result['grasps'].append(dict(name=obj.removesuffix('_1').replace('_',' '),id=r['id'],lift=round(r['lift']*100,1),
                                         img=pictures([z[k] for k in ['held','offset','empty']],256)))
    assert result['grasps']
    template = Path(__file__).with_name('walkthrough.html').read_text()
    for key,uri in plates.items():
        placeholder = '__FIG_' + key.upper() + '__'
        assert template.count(placeholder) == 1
        template = template.replace(placeholder,uri)
    assert template.count('__ARCHIVE__')==1
    out=DEST/'motion-tokens-explained.html'
    out.write_text(template.replace('__ARCHIVE__',json.dumps(result,separators=(',',':'),allow_nan=False).replace('</','<\\/')))
    print(out, out.stat().st_size)


if __name__=='__main__':
    build()
