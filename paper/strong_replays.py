"""Build a portable, task-indexed viewer for complete paired foundation-clock waves."""
import base64
import io
import json
from pathlib import Path
from PIL import Image
import numpy as np


STUDIES = {
    'foundation_clock': 'Clock trained on π0.5 imitation cost',
    'foundation_outcomes': 'Clock trained on task outcomes',
    'unseen_instructions': 'Frozen clock on new LIBERO-90 instructions',
    'full_transfer': 'Frozen clock on the remaining 60 LIBERO-90 instructions',
    'predictive_token': 'Plan-conditioned predictive token',
    'contact_forks': 'Outcome training near predicted grasps or releases',
    'foundation_scale/small_long': '240 training windows · long-horizon',
    'foundation_scale/large_long': '1,920 training windows · long-horizon',
    'foundation_scale/small_new': '240 training windows · new instructions',
    'foundation_scale/large_new': '1,920 training windows · new instructions',
}


def jpeg(img):
    out=io.BytesIO()
    im=Image.fromarray(img).convert('RGB')
    im.thumbnail((128,128))
    im.save(out,format='JPEG',quality=74)
    return base64.b64encode(out.getvalue()).decode('ascii')


def record(path,mode):
    with np.load(path) as z:
        values=np.asarray(z['scores'])
        return dict(mode=mode,success=bool(z['success']),steps=int(z['steps']),cuts=z['cuts'].tolist(),
                    times=z['frame_times'].tolist(),front=[jpeg(f) for f in z['rgb']],wrist=[jpeg(f) for f in z['wrist']],
                    gripper=z['action'][:,-1].round(3).tolist(),score=[round(float(x),3) if np.isfinite(x) else None for x in values])


def build(archive,out):
    folder=out/'motor-studies';folder.mkdir(exist_ok=True)
    study=archive/'full_chunks_dec25'
    names={}
    foundation=archive/'multichunk/foundation/analysis/metrics.json'
    if foundation.is_file():
        names={(r['suite'],r['task']):r['instruction'] for r in json.loads(foundation.read_text()).get('tasks',[])}
    choices=[]
    for name,title in STUDIES.items():
        dest=study/name;file=dest/'outcomes.json'
        if not file.is_file():continue
        outcomes=json.loads(file.read_text())
        if not outcomes.get('complete_starts'):continue
        proto=json.loads((dest/'protocol.json').read_text())
        for ins in proto.get('instructions',[]):names[(ins['suite'],ins['task'])]=ins['instruction']
        for case in proto['native_panel']:
            t,i=case['task'],case['init']
            if i not in outcomes['complete_starts']:continue
            stem=name.replace('/', '_') + f'_t{t:02d}_i{i:02d}'
            paths=[dest/'native'/f't{t:02d}_i{i:02d}_{m}.npz' for m in proto['modes']]
            if not all(p.is_file() for p in paths):continue
            output=folder/(stem+'.js')
            if not output.exists() or output.stat().st_mtime<max(p.stat().st_mtime for p in paths):
                with np.load(paths[0]) as z:digest=str(z['sim_digest'])
                arms=[record(p,m) for p,m in zip(paths,proto['modes'])]
                payload=dict(digest=digest,arms=arms)
                temp=output.with_suffix('.part');temp.write_text('window.replay='+json.dumps(payload,separators=(',',':'))+';');temp.replace(output)
            choices.append(dict(file=output.name,study=title,task=names.get((case['suite'],t),f"LIBERO-{case['suite']} task {t}"),init=i))
    if choices:
        source=Path(__file__).with_name('strong_replays.html').read_text()
        (folder/'index.html').write_text(source.replace('{{CATALOG}}',json.dumps(choices,ensure_ascii=False).replace('<','\\u003c')))
    return len(choices)
