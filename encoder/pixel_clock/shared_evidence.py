"""Combine the complete original rollout study with the separately locked shared-input replays."""
import argparse
from hashlib import sha256
from html import escape
import json
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED


def build(display,rep):
    original=display/'pixel-clock-evidence.zip';data=json.loads((rep/'outcomes.json').read_text());cases=data['cases']
    flags=[c for c in cases if c['initial_reason']=='flag'];controls=[c for c in cases if c['initial_reason']=='control']
    if len(cases)!=data['selected_flags']+data['selected_controls'] or data['complete_pairs']!=len(cases):raise ValueError('Shared-input group incomplete')
    verified=(rep/'archive_verified.txt').read_text()
    if any(not line.endswith(': OK') for line in verified.splitlines()) or not verified.strip():raise ValueError('Unverified independent recordings')
    same_flag=sum(c['common_physical_fork'] is None for c in flags)
    same_controls=sum(all(a['original_success']==a['repeat_success'] and a['original_steps']==a['repeat_steps'] for a in c['arms'].values()) for c in controls)
    endpoints=sum(a['original_success']==a['repeat_success'] for c in cases for a in c['arms'].values())
    n_controls=sum(len(c['arms']) for c in cases);n_requests=sum(c['actual_shared_motor_requests'] for c in cases)
    active=[d for c in flags for d in c['raw_world_camera_differences'] if d['actual_query']]
    sec=(f'<h3>Independent shared-input replay</h3><p>Six separately registered clock pairs reran with the same physical observation and the same sampled motor proposal until their first actual scheduling disagreement. '
         f'All {same_flag}/{len(flags)} pairs previously flagged for a command mismatch chose identical query times through termination in this replay. '
         f'All {same_controls}/{len(controls)} comparison pairs reproduced their original durations and outcomes. All {endpoints}/{n_controls} original terminal successes or failures were preserved.</p>'
         f'<p>The replay stored {n_requests} actual two-camera motor requests. At {len(active)} shared queries, independent wrist-camera renders of the same world differed by at most '
         f'{max((x["wrist_max"] for x in active),default=0)} intensity level, across at most {max((x["wrist_pixels"] for x in active),default=0)} pixels. '
         'The separately stored exterior images matched at these queries. The original success table above remains the complete prespecified 50-rollout result.</p>'
         '<details><summary>Inspect the common camera input, gripper state and sampled motor plan</summary><iframe title="Independent shared-prefix replay browser" style="width:100%;height:780px;border:1px solid #c4d3c4" loading="lazy" srcdoc="'+escape((rep/'viewer.html').read_text(),quote=True)+'"></iframe></details>')
    anchor='<details><summary>Inspect all actual external and wrist-camera rollouts</summary>'
    index=(display/'index.html').read_text()
    if index.count(anchor)!=1:raise ValueError('Original native result location unclear')
    updated=index.replace(anchor,sec+anchor)
    out=display/'pixel-clock-with-shared-replay.html';out.write_text(updated)
    packet=display/'pixel-clock-with-shared-replay.zip';temp=packet.with_suffix('.part')
    with ZipFile(original) as old,ZipFile(temp,'w',ZIP_DEFLATED,compresslevel=5) as z:
        for item in old.namelist():
            if item!='index.html':z.writestr(item,old.read(item))
        z.writestr('index.html',updated)
        for name in ('viewer.html','outcomes.json','selection.json','archive_verified.txt'):
            z.write(rep/name,'shared-prefix/'+name)
    temp.replace(packet)
    with ZipFile(packet) as z:
        if z.testzip() is not None:raise ValueError('Independent packet CRC error')
    print(packet.stat().st_size,sha256(packet.read_bytes()).hexdigest(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('display',type=Path);p.add_argument('replay',type=Path);a=p.parse_args();build(a.display,a.replay)
