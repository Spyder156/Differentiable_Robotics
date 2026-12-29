"""Build the offline physical credit reader from measured branch receipts."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from PIL import Image
from protocol import sha, write


def source_table(rows):
    summary = {}
    for split in ('fit', 'validation', 'all'):
        subset = [r for r in rows if split == 'all' or r['split'] == split]
        counts = Counter(tuple(r['goals']) for r in subset)
        summary[split] = dict(n=len(subset), eligible=sum(r['fork'] >= 0 and r['exact'] for r in subset),
                              exact=sum(r['exact'] for r in subset),
                              now_only=counts[1, 0], wait_only=counts[0, 1],
                              both=counts[1, 1], neither=counts[0, 0])
    return summary


def camera_atlas(path, rgb, wrist):
    n, h, w, _ = rgb.shape
    assert wrist.shape == rgb.shape
    cols = 10
    if not path.is_file():
        atlas = Image.new('RGB', (cols*w*2, ((n+cols-1)//cols)*h))
        for i in range(n):
            x,y=(i%cols)*2*w,(i//cols)*h
            atlas.paste(Image.fromarray(rgb[i]), (x,y))
            atlas.paste(Image.fromarray(wrist[i]), (x+w,y))
        atlas.save(path,format='WEBP',lossless=True,method=2)
    return dict(width=w,height=h,cols=cols)


def transfer_assets(root, out):
    directory=root/'blind_extension'
    scores=read(root,'blind_extension/scores.json')
    if not scores:return [],{}
    decisions=json.loads((directory/'readout_choices.json').read_text())
    original_ids={k:i for i,k in enumerate(decisions['ids'])}
    dest=out/'transfer';dest.mkdir(exist_ok=True);rows=[];photos={}
    for target in scores['rows']:
        index=target['id'];dims={};steps=[];calls=[];pair=[target['goals']['now'],target['goals']['wait']]
        for arm in ('now','wait'):
            file=directory/'branches'/(index+'_'+arm+'.npz')
            with np.load(file) as z:
                ticks=z['film_ticks'].astype(int).tolist();name=index+'_'+arm+'.webp'
                d=camera_atlas(dest/name,z['film_front'],z['film_wrist'])
                assert ticks[0]==0 and ticks[-1]==int(z['steps']) and int(z['goal'])==target['goals'][arm]
                dims[arm]=dict(atlas='transfer/'+name,ticks=ticks,**d)
                steps.append(int(z['steps']));calls.append(len(z['launch']))
                if arm=='now':
                    row=dict(id=index,suite=target['suite'],init=target['init'],task=target['task'],instruction=str(z['instruction']),fork=target['fork'],
                             cause=str(z['cause']),goals=pair,jaw=z['plan'][:,6].astype(int).tolist() if target['eligible'] else [],scope='transfer')
        if index in original_ids:
            i=original_ids[index];row['clock']={k:dict(selected=decisions['predictions'][k+'_selected']['score'][i],
                                                    initial=decisions['predictions'][k+'_initial']['score'][i]) for k in ('turn','direct')}
        rows.append(dict(**row,steps=steps,calls=calls));photos[index]=dims
    return rows,photos


def photo_assets(root, out, rows):
    index = {}
    for r in rows:
        pair = {}
        for arm in ('now', 'wait'):
            source = root/'replay'/(r['id']+'_'+arm+'.npz')
            if not source.exists():
                continue
            with np.load(source) as z:
                rgb, wrist, ticks = z['rgb'], z['wrist'], z['ticks'].tolist()
                name = str(source.stem)+'.webp'
                d = camera_atlas(out/name,rgb,wrist)
                assert len(ticks)==len(rgb)
                pair[arm]=dict(atlas=name,ticks=ticks,**d,
                               replay_errors=json.loads(str(z['errors'])),capture_sha256=sha(source))
        if len(pair) == 2:
            index[r['id']] = pair
    return index


def read(root, name):
    p = root/name
    return json.loads(p.read_text()) if p.is_file() else None


def build(root):
    out = root/'reader'
    out.mkdir(exist_ok=True)
    summary = read(root, 'primary/source.json')
    if not summary:
        raise RuntimeError('Primary source receipt has not been published.')
    rows = summary['rows']
    compact = [{k:r[k] for k in ('id','suite','task','init','split','fork','goals','steps','calls','cause','exact')} for r in rows]
    for r, original in zip(compact, rows):
        with np.load(root/'branches'/(r['id']+'_now.npz')) as z:
            instr = str(z['instruction']) if 'instruction' in z else None
            r['instruction'] = instr
            r['jaw'] = z['plan'][:,6].astype(int).tolist() if r['fork'] >= 0 else []
    audits = read(root, 'target_audit.json') or {}
    late=read(root,'late_controls.json') or {}
    if 'matched_cadence/wave8' in late.get('matched',{}):
        audits.setdefault('matched',{})['matched_cadence/wave8']=late['matched']['matched_cadence/wave8']
    data = dict(rows=compact, source=source_table(rows), photos=photo_assets(root,out,rows),
                strict=summary['strict_eligible'], target=audits.get('matched',{}), fits={},
                deployment=read(root,'reader/deployment/manifest.json'), blind=read(root,'blind_forks/scores.json'), extension=read(root,'blind_extension/scores.json'), protocol=summary['protocol'])
    for mode in ('direct','turn'):
        f = read(root, 'primary/models/reward_fixed_'+mode+'_11.json')
        if f:
            data['fits'][mode] = {k:f[k] for k in ('selected','fit','validation','gradient_first_step','identical_motor','trainable')}
            divisions = {part: [r for r in compact if r['split']==part and r['exact'] and r['fork']>=0] for part in ('fit','validation')}
            candidate = f['candidates'][0]
            for part, records in divisions.items():
                logits, initial = f[part]['logit'], candidate[part]['logit']
                assert len(records)==len(logits)==len(initial)
                for r, after, before in zip(records, logits, initial):
                    r.setdefault('clock', {})[mode] = dict(selected=after, initial=before)

    data['transferRows'],data['transferPhotos']=transfer_assets(root,out)
    write(out/'evidence.json',data)
    code = Path(__file__).with_name('reader.html').read_text()
    (out/'index.html').write_text(code.replace('/*__ACTUAL_EVIDENCE__*/null',json.dumps(data,separators=(',',':')).replace('</','<\\/')))
    print(out/'index.html',len(data['photos']),len(rows),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    build(parser.parse_args().root)
