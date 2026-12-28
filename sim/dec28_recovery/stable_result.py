"""Physical table validity, action count, confidence interval and archive provenance."""
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np
def main(root):
    blocks={};manifest={}
    for name,n in [('affected_replay',8),('fresh_plates',64)]:
        sub=root/name;dest=sub/'destination';rows=[];pairs={};z=[];controls=0
        for p in sorted((dest/'test').glob('*.json')):
            r=json.loads(p.read_text());pair=(r['group'],r['rep'])
            if pair in pairs:assert pairs[pair]==r['digest']
            pairs[pair]=r['digest']
            for a in r['destinations']:
                j=a['destination'];record=dict(group=r['group'],rep=r['rep'],mug=r['mug'],goal=j,success=int(a['on_plates'][j]),wrong=int(a['on_plates'][1-j]),abstained=a['decision_status']=='abstained')
                xyz=np.asarray(a['physics_plate_xyz']);z.extend(xyz[:,2].tolist())
                with np.load(p.with_name(p.stem+f'_d{j}.npz'))as f:
                    commands=f['action'];assert np.isfinite(commands).all();assert len(commands)==(0 if record['abstained']else 230);controls+=len(commands)
                rows.append(record)
        assert len(rows)==n
        blocks[name]=dict(n=n,success=sum(r['success']for r in rows),wrong_plate=sum(r['wrong']for r in rows),preaction_abstentions=sum(r['abstained']for r in rows),native_controls=controls,
            plateau_z_m=[min(z),max(z)],requests_same_fingerprint=len(pairs),by_goal=[[sum(r['success']for r in rows if r['goal']==g),sum(r['goal']==g for r in rows)]for g in range(2)],rows=rows)
        for p in sorted(sub.rglob('*')):
            if p.is_file():manifest[str(p.relative_to(root))]=sha256(p.read_bytes()).hexdigest()
    d=json.loads((root/'fresh_plates/destination/results.json').read_text());a=d['summary']['all']
    text=['# Transfer to a physical destination specified by an image','',f"The first frozen deployment placed the instructed mug on the pictured plate in 58/64 requests. Four blue-goal requests aborted because the randomized scene left that plate off the table. Its native height was 0.003–0.016 m versus a tabletop height around 0.439 m. The first deployment remains in [the original report](FOLLOWUP.md).",'',
          'For the replication, scene preparation restores both target surfaces to the observed tabletop Z and orientation of the source-development plate before every approach. This rule applies to every scene and receives no policy outcomes. All weights, visual goal exemplars, camera geometry, control schedules, photometric matching and native success criteria are identical to the frozen transfer. Simulator state was used to construct and audit scenes. The robot still receives no native object pose or destination ID.','',
          '|Matched physical study|Requests|Correct plate|Wrong plate|No command issued|Native controls|Measured plate z range (m)|','|---|---:|---:|---:|---:|---:|---:|']
    for k,b in blocks.items():text.append(f"|{k}|{b['n']}|{b['success']}|{b['wrong_plate']}|{b['preaction_abstentions']}|{b['native_controls']}|{b['plateau_z_m'][0]:.4f} to {b['plateau_z_m'][1]:.4f}|")
    text+=['',f"On the fresh panel, always supplying the blue exemplar solves {a['constant_alpha']}/64 and swapping the two exemplars solves {a['swapped_cue_correct']}/64. The paired fresh-layout 95% interval for correct cue versus always-blue is {100*d['paired_vs_default_delta_95'][0]:.1f} to {100*d['paired_vs_default_delta_95'][1]:.1f} percentage points. These results test a new physical destination and an engineered image goal, not open-vocabulary object discovery.",'', '![Physical image-goal transfer on fresh layouts](fresh_plates/destination/visual_goal_native.png)','','[Open every paired camera rollout and both genuine image prompts](fresh_plates/destination/visual_goal.html).']
    (root/'VISUAL_GOAL_REPLICATION.md').write_text('\n'.join(text)+'\n');(root/'stable_destination.json').write_text(json.dumps(blocks,indent=2))
    files=['stable_destination.json','VISUAL_GOAL_REPLICATION.md','code/secure_table_test.sh','code/stable_result.py','code/stable_world.py','code/stable_observed.py','code/stable_prep.py','code/fresh_view.py']
    for k in files:manifest[k]=sha256((root/k).read_bytes()).hexdigest()
    (root/'stable_checksums.json').write_text(json.dumps(manifest,indent=2));print({k:(b['n'],b['success'],b['preaction_abstentions'],b['plateau_z_m'])for k,b in blocks.items()})
if __name__=='__main__':main(Path(sys.argv[1]))
