"""Join the prespecified source replay and actual RGB on the HDD, producing a standalone reader."""
import argparse
import base64
import io
import json
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image


def render(root):
    study=root/'matched_dual_actor'
    mini=json.loads((study/'example.json').read_text()); eid=mini['episode'];assert eid==388
    meta=json.loads((root/'overnight_physics/dualview/ordered/inputs/tasks.json').read_text())
    episode=root/'data/libero_subset/data'/f'chunk-{eid//1000:03d}'/f'episode_{eid:06d}.parquet'
    frames=pq.read_table(episode,columns=['image','wrist_image','frame_index','task_index','episode_index']).to_pydict()
    assert frames['frame_index']==list(range(mini['length'])) and set(frames['episode_index'])=={eid} and set(frames['task_index'])=={mini['task']}
    def compact(camera):
        result=[]
        for frame in frames[camera]:
            with Image.open(io.BytesIO(frame['bytes'])) as img:
                img.thumbnail((224,224));buf=io.BytesIO();img.convert('RGB').save(buf,format='JPEG',quality=76)
                result.append('data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode('ascii'))
        return result
    payload={'task':meta[str(mini['task'])],'front':compact('image'),'wrist':compact('wrist_image'),'models':{},'summary':{}}
    for name,d in [('1,800 updates',study),('18,000 updates',study/'mature')]:
        if not (d/'example.json').exists():continue
        val=json.loads((d/'example.json').read_text());assert val['episode']==eid
        payload['models'][name]=val
        if (d/'audit/summary.json').exists():payload['summary'][name]=json.loads((d/'audit/summary.json').read_text())
    if (study/'native_training_gain.json').is_file():
        payload['native']=json.loads((study/'native_training_gain.json').read_text())['outcomes']
    if (study/'terminal/native_results.json').is_file():
        payload['fork']=json.loads((study/'terminal/native_results.json').read_text())
    if (study/'terminal_extension/native_results.json').is_file():
        payload['extension']=json.loads((study/'terminal_extension/native_results.json').read_text())
    full_return=root/'matched_dual_native/return_heads_complete.json'
    if full_return.is_file():
        heads=json.loads(full_return.read_text())
        assert heads['common_starts']==40 and heads['all_four_reset_hashes_equal']
        payload['repeated_return']={k:{'goals':v['goals'],'n':v['n'],'mean_second_phase':sum(int(a)*n for a,n in v['second_phase_hist'].items())/sum(v['second_phase_hist'].values())}for k,v in heads['native'].items()}
    if (study/'architecture.svg').is_file():
        payload['figure']='data:image/svg+xml;base64,'+base64.b64encode((study/'architecture.svg').read_bytes()).decode('ascii')
    page=Path(__file__).with_name('reader.html').read_text()
    (study/'replay.html').write_text(page.replace('__PAYLOAD__',json.dumps(payload,separators=(',',':')).replace('</','<\\/')))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);render(p.parse_args().root)
