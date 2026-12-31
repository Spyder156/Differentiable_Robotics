"""Build an offline, synchronized native stereo replay browser from all enrolled real trajectories."""
import json
from pathlib import Path
import shutil
import numpy as np
from PIL import Image
from attention_rollout_protocol import NATIVE,digest
from attention_rollout_publication import open_allowed


def film(path,output):
    if output.is_file():return json.loads(output.with_suffix('.json').read_text())
    output.parent.mkdir(parents=True,exist_ok=True)
    with np.load(path) as z:
        images=z['frames']
        assert images.shape[1:]==(2,64,64,3) and len(images)==len(z['frame_ticks'])
        tiles=np.concatenate((images[:,0],images[:,1]),axis=2).reshape(-1,128,3)
        temp=output.with_name(output.name+'.part')
        Image.fromarray(tiles).save(temp,'WEBP',quality=76,method=4)
        entry=dict(id=str(z['id']),arm=str(z['arm']),suite=str(z['suite']),task=int(z['task']),
                   layout=int(z['layout']),instruction=str(z['instruction']),steps=int(z['steps']),goal=bool(z['goal']),
                   shots=z['frame_ticks'].tolist(),queries=z['pi_ticks'].tolist(),
                   candidate=int(z['candidate']),events=z['event_ticks'].tolist(),checks=z['inspect_ticks'].tolist(),
                   cached=int((z['update_kind']=='cached_second').sum()),passes=int(z['passes'].sum()),
                   relative=str(output.relative_to(NATIVE/'reader')),raw='../'+str(path.relative_to(NATIVE)))
    output.with_suffix('.json').write_text(json.dumps(entry,separators=(',',':'))+'\n')
    temp.replace(output)
    return entry


def development():
    root=NATIVE/'reader'
    records={}
    for stage in ('fit','validation'):
        if not (NATIVE/'forks'/stage/'verified.json').is_file():continue
        folder=NATIVE/'raw'/stage
        records[stage]=[film(p,root/'media'/stage/(p.stem+'.webp')) for p in sorted(folder.glob('*.npz'))]
    template=Path(__file__).with_name('attention_rollout_reader.html').read_text()
    template=template.replace('Native attention trials','Source attention forks').replace(
        '<p><a href="native-compute.pdf">','<p><a href="../forks/fit/verified.json">Source fit verification</a> · <a href="../forks/validation/verified.json">Calibration verification</a></p><p hidden><a href="native-compute.pdf">')
    payload=json.dumps(records,separators=(',',':'),ensure_ascii=True).replace('</','<\\/')
    tmp=root/'source.tmp';tmp.write_text(template.replace('/*NATIVE_DATA*/{}',payload));tmp.replace(root/'source.html')

def main():
    if not open_allowed('test'):raise RuntimeError('Held choice locks are pending.')
    root=NATIVE/'reader';root.mkdir(exist_ok=True,parents=True)
    stages=['stock','whole_11','repeat_22','repeat_33','budget','live','test','disturbed','rolling','learned']
    records={}
    for name in stages:
        if name in ('test','disturbed') and not (NATIVE/'forks'/name/'verified.json').is_file():continue
        manifest=NATIVE/'manifests'/(name+'.json')
        if not manifest.is_file():continue
        roster=json.loads(manifest.read_text())
        folder=NATIVE/'raw'/name
        paths=sorted(folder.glob('*.npz'))
        if len(paths)!=len(roster['jobs']):continue
        group='whole' if name in ('stock','whole_11') else name
        out=records.setdefault(group,[])
        for path in paths:
            out.append(film(path,root/'media'/name/(path.stem+'.webp')))
    template=Path(__file__).with_name('attention_rollout_reader.html').read_text()
    payload=json.dumps(records,separators=(',',':'),ensure_ascii=True).replace('</','<\\/')
    temp=root/'index.tmp'
    temp.write_text(template.replace('/*NATIVE_DATA*/{}',payload))
    temp.replace(root/'index.html')
    return root/'index.html'


if __name__=='__main__':
    import sys
    if '--source' in sys.argv:development()
    else:main()
