from pathlib import Path
import datetime,json,sys
from protocol import save,sha

def finish(root):
    main=json.loads((root/'scores.json').read_text());token=json.loads((root/'single_token/scores.json').read_text());diag=json.loads((root/'diagnostic_scores.json').read_text())
    src=json.loads((root/'models/fit.json').read_text());seq=json.loads((root/'single_token/fit.json').read_text())
    assert main['audit']['starts']==32 and token['audit']['starts']==16 and src['training_physical_paths']==120
    for rd,num in [(root/'native_source',75),(root/'features',75),(root/'validation',15),(root/'test',32),(root/'single_token/test',16),(root/'diagnostic',32)]:
        assert len(list(rd.glob('*.npz')))==num and not list(rd.glob('*.part')),rd
    def arm(d,m):return d['arms']['matched'][m]
    def interval(d,scale=1):return f"{scale*d['mean']:+.2f} [{scale*d['task95'][0]:+.2f}, {scale*d['task95'][1]:+.2f}]"
    def segment(d,geo,dr,name):
        a=d['audit'];ga=arm(d,geo);da=arm(d,dr);pair=d['paired']['matched'][geo+' minus '+dr]['hand_rmse_mm'];n=ga['hand_rmse_mm']['n'];h=d['both_correct_at_start']['matched']
        return f"{name} covered {a['starts']} native starts and {a['goals']} ordered prompts. Of these starts, {a['matched_start_count']} met all registered physical endpoint and mid-route separation criteria. For these matched goals, direct and geometry hand-path RMSE were {da['hand_rmse_mm']['mean']:.2f} and {ga['hand_rmse_mm']['mean']:.2f} mm. Geometry minus direct was {interval(pair)} mm, 95% task-cluster interval. Geometry completed {int(ga['whole_hit']['total'])}/{n} whole routes and direct completed {int(da['whole_hit']['total'])}/{n}. Each measured physical path preferred its own order by over 2 mm, simultaneously in both directions, on {int(h[geo]['total'])}/{h[geo]['n']} geometry starts and {int(h[dr]['total'])}/{h[dr]['n']} direct starts."
    s=['# Can a robot preserve the order of a physical route?','',segment(main,'ordered_geometry','ordered_direct','Dense pictured routes'),'',segment(token,'geometry_token','direct_token','One fixed 96D token'),'', '## What the interventions moved','']
    for d,a,b,n in [(main,'ordered_geometry','geometry_swapped','Full dense prompt exchange'),(main,'ordered_geometry','geometry_swapped_area','Only dense signed areas exchanged'),(token,'geometry_token','geometry_token_swapped','Whole geometry-token exchange'),(token,'geometry_token','geometry_token_zero_spatial','Visual–visual area clamped'),(token,'geometry_token','geometry_token_zero_time','Time–visual areas clamped')]:
        v=d['paired']['matched'][a+' minus '+b]['hand_rmse_mm'];s.append(f"- {n}. Ordinary minus intervened hand error {interval(v)} mm.")
    v=diag['task_balanced_accuracy']['all_distinct'];s+=['','## Recognizing the realized order','',f"On {diag['included_per_modality']} distinct observed physical paths with more than 2 mm margin between alternatives, full raw-sensor time-aligned comparison chose the physically closer goal on {100*v['raw1260']['aligned']['mean']:.1f}%, versus {100*v['raw1260']['signed_area']['mean']:.1f}% for the raw geometric area and {100*v['raw1260']['set']['mean']:.1f}% for unordered nearest-frame matching. The same three results in 64D were {100*v['actor64']['aligned']['mean']:.1f}%, {100*v['actor64']['signed_area']['mean']:.1f}%, and {100*v['actor64']['set']['mean']:.1f}%. The endpoint is shared. This is recognition of movement after it occurs.",'', '## What was measured','',
        f"The public simulator renders an exterior 256×256 RGB view. The study uses 96×96 recordings, 1,260 regional image-change measurements and 64 source-fitted camera coordinates. The dense signed descriptor includes all 2,016 visual channel pairs, while the single token additionally uses four known clock coordinates. Its common source action-code basis retains {100*seq['source_action_code_variance_retained']:.4f}% of source motor variance in 96 dimensions and {100*seq['source_variance_top8']:.2f}% in the first eight. Models learned from 120 source demonstrations and 30 source validation demonstrations. Roots, reference images, all 64 measured controls, receipts and physical outcomes are archived. These are low-level hand/jaw route goals at a fixed horizon, not full language-conditioned LIBERO task completions. This camera is a regional motion sensor distinct from the project's DINO and INERTIA encoders.",'',
        '[Inspect every dense trajectory](index.html) · [Inspect the one-token transfer](single_token/index.html) · [Full-sensor order recognition](diagnostic_scores.json) · [Dense paired results](scores.json) · [Single-token paired results](single_token/scores.json).']
    qa=token['audit']
    ceiling=arm(token,'codec_ceiling');still=arm(token,'hold')
    s[5:5]=[
        '',
        f"The one-token motor received exactly one 96D code for the entire 64-control route. When supplied the code computed from the true demonstration commands, it achieved {int(ceiling['whole_hit']['total'])}/{ceiling['whole_hit']['n']} whole-route successes and {ceiling['hand_rmse_mm']['mean']:.2f} mm hand RMSE. Holding the hand still gave {still['hand_rmse_mm']['mean']:.2f} mm. This comparison separates the motor's achievable precision from the visual encoder's ability to infer the right code on a new scene.",
        '',
        f"Across {qa['exact_swapped_replicas']} direct and geometry token exchanges, the entire applied command stream, measured robot state and rendered camera sequence matched the opposite order's ordinary execution exactly. Changing the token really changed the robot's movement. The whole-route criterion independently measures whether it changed enough to hit the requested physical waypoints."
    ]
    (root/'FINDINGS.md').write_text('\n'.join(s)+'\n')
    files={}
    for f in sorted(root.rglob('*')):
        rel=f.relative_to(root)
        if not f.is_file() or 'logs' in rel.parts or '__pycache__' in rel.parts or f.name in ('verified.json','complete') or f.suffix=='.part':continue
        files[str(rel)]=sha(f)
    save(root/'verified.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),files=files,dense=main['audit']['rollouts'],one_token=token['audit']['rollouts'],source_histories=75,validation_controller_rollouts=15*24,main_start_matches=main['audit']['matched_start_count'],single_start_matches=token['audit']['matched_start_count'],controller_shared_prefix_checks=main['audit']['matched_fingerprint_replays']+token['audit']['matched_fingerprint_replays']))
    (root/'complete').write_text(sha(root/'verified.json')+'\n')
if __name__=='__main__':finish(Path(sys.argv[1]))
