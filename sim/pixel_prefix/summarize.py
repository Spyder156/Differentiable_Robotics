"""Report independent and shared-input native outcomes for the entire selected subset."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('original',type=Path)
    a=p.parse_args();sel=json.loads((a.root/'selection.json').read_text());cases=[]
    for row in sel['rows']:
        stem=row['key'];record=a.root/'native'/(stem+'.json')
        if not record.exists():continue
        run=json.loads(record.read_text());raw=run['raw_world_camera_differences']
        with np.load(a.root/'native'/(stem+'__common.npz')) as comm:
            times=comm['times'];plans=comm['plans'];seeds=comm['seeds']
            if not np.array_equal(times,run['common_query_times']) or len(plans)!=len(times):
                raise ValueError('Shared request archive incomplete')
            n=len(times)
            for j,t in enumerate(times):
                expected=int.from_bytes(sha256(f'fclock/{row["task"]}/{row["init"]}/{j}'.encode()).digest()[:8],'little')
                if int(seeds[j])!=expected:raise ValueError('Common noise differs')
            if comm['rgb'].shape!=comm['wrist'].shape or len(comm['q'])!=n:raise ValueError('Missing true common motor inputs')
            info={}
            for mode in row['modes']:
                original=a.original/'native'/f"t{row['task']:02d}_i{row['init']:02d}_{mode}.npz"
                with np.load(original) as orig,np.load(a.root/'native'/(stem+'__'+mode+'.npz')) as rep:
                    if not np.array_equal(rep['plans'][:n],plans):raise ValueError('The arms used different plans during the shared prefix')
                    for j,t in enumerate(rep['cuts']):
                        end=int(rep['cuts'][j+1]) if j+1<len(rep['cuts']) else len(rep['action'])
                        if not np.array_equal(rep['action'][t:end],rep['plans'][j,:end-t]):raise ValueError('Command is not the released motor output')
                    info[mode]=dict(original_success=bool(orig['success']),repeat_success=bool(rep['success']),
                                    original_steps=int(orig['steps']),repeat_steps=int(rep['steps']))
        cases.append(dict(key=stem,initial_reason=row['reason'],original_first_early_command=row['first_early_command'],
            common_physical_fork=run['fork'],fork_fingerprint=run['fork_digest'],actual_shared_motor_requests=n,
            raw_world_wrist_only_ticks=[r['t'] for r in raw if r['wrist_pixels'] and not r['front_pixels']],
            raw_world_camera_differences=raw,arms=info))
    result=dict(registered_pairs=sel['all_pairs'],all_original_command_flags=sel['all_flagged'],selected_flags=sel['selected_flags'],
                selected_controls=sel['controls'],complete_pairs=len(cases),cases=cases)
    dest=a.root/'outcomes.json';tmp=dest.with_suffix('.part');tmp.write_text(json.dumps(result,indent=2));tmp.replace(dest)
    print(json.dumps(result))


if __name__=='__main__':main()
