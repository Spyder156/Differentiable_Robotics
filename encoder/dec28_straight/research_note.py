"""Create a compact, self-contained report from the checksum-verified evidence."""
import argparse
import json
from pathlib import Path


def load(root,name):
    return json.loads((root/name).read_text())


def percentage(x):
    return f'{100*x:.1f}%'


def points(estimate):
    low,high=estimate['ci']
    return f"{100*estimate['delta']:+.1f} percentage points (95% interval {100*low:+.1f} to {100*high:+.1f})"


def run(root):
    source=load(root,'summary.json')
    methods=source['methods']
    lines=['# What does straightening the robot’s visual trajectory buy?',
           '',
           'The camera representation can preserve the identity of an object and distinguish jaw movement from a camera shift. Predicting which robot command will reach a new goal image is harder. We measured these abilities separately and tested the final policy in the simulator.',
           '', '## What the geometry measures','',
           'Across 379 demonstrations of ten excluded instructions, the median bend was **101.3° for DINO and 40.6° for the original INERTIA**. Keeping the same 32 principal coordinates per image region, INERTIA measured 33.5° before whitening and 97.8° after whitening. A distance used by the action cutter has to specify its metric. A sharp sampled turn alone does not establish non-differentiability.',
           '',
           'INERTIA trained to predict in its native metric and evaluated in that metric identified the right command on **31.1%** of seven-way physical goals versus **25.7%** for the whitened training and scoring control. The paired difference was +5.4 percentage points (95% task interval +1.1 to +10.6). Changing only the distance of the original whitened model gave 24.4%. DINO also benefited from native-metric training and scoring.',
           '', '## What survives training','',
           '1,183 demonstrations from 30 source instructions trained the representation. We used 131 source-validation demonstrations for selection. The filmstrip viewer and held-out action results use 379 additional demonstrations over ten excluded instructions. Source-fitted action probes see the image and its one-step difference. The physical event and identity readouts have their own disjoint calibration starts.',
           '',
           '| Camera | Signed turn loss ↓ | Scene rank | Native command MAE ↓ | Jaw/arm/jitter ID | Three-way goal | Delivered mug ID |',
           '|---|---:|---:|---:|---:|---:|---:|']
    chosen=['Raw DINO','INERTIA v1c','Mild small straight','Guarded small prediction','Guarded small straight',
            'Guarded large prediction','Guarded large straight','Same-site control','Spatial transport',
            'Pixel frozen prediction','Pixel frozen straight','Pixel lastblock prediction','Pixel lastblock straight']
    for name in chosen:
        if name not in methods:continue
        model=methods[name]
        def get(key,fmt):
            return fmt(model[key]['value']) if key in model else '—'
        numbers=[get(key,lambda v:f'{v:.3f}') for key in ['signed_turn_loss','scene_rank','expert_command_mae']]
        numbers += [get(key,percentage) for key in ['physical_event_accuracy','goal_planning_accuracy','delivered_mug_identity']]
        lines.append('| '+' | '.join([name]+numbers)+' |')
    lines += ['','The first three principal components absorb nearly the entire motion trajectory under the mild penalty. The covariance guard preserves more useful dimensions. At full width the 96-coordinate straightened model beats its prediction-only peer on physical events and mug identity. Repeating the probes on the 32 coordinates used by the controller gives **88.1% versus 88.9%** on event recognition and **94.3% versus 93.8%** on mug identity. The full-width improvement does not carry through this bottleneck.',
              '', 'The 28-frame true-pixel probes use a different frame sample and shorter measurement window. Rank and command error are directly comparable within the last four rows. The independent native event, goal and mug assays use the same starts across all cameras. A zero command has source-held-out action MAE 0.263; the previous expert command scores 0.017. The camera-only linear action readouts remain weak.','']
    target=source['contrasts'].get('Pixel lastblock straight minus Pixel lastblock prediction',{})
    if target:
        lines+=['The actual final DINO block received 1,500 updates per seed and condition. Compared with a prediction-only final block, the added straightening loss changed native event recognition by '+points(target['physical_event_accuracy'])+', and three-way goal selection by '+points(target['goal_planning_accuracy'])+'.','']
    lines+=['## Selecting an actual robot command','',
            'We executed all seven alternatives from each identical native starting state. The learned worlds saw 240 such starting states during training and 60 for calibration. We evaluated 30 held-out states for one command and 20 fresh states for two commands. Two-command evaluation scores the 42 cases requiring distinct commands. Every candidate leads to a separately simulated physical endpoint.',
            '',
            '| Goal | Paired learned world | Nearest 16 source effects | Uniform choice |','|---|---:|---:|---:|',
            '| One command | 30.5% | 31.4% | 14.3% |',
            '| Two distinct commands | 3.61% | 4.17% | 2.04% |',
            '', 'Learning from seven alternatives at one state improved over the demonstration-only world (30.5% versus 21.4%). A nearest-neighbor reference preserved this improvement using stored source action effects. Reobserving the real intermediate camera changed the learned world’s second move on 65.6% of requests; exact choice changed from 3.61% to 3.41%. The retrieved-effect model improved from 4.17% to 5.00% under the same midpoint intervention. Neither result establishes precise multi-step visual planning.','']
    precision_path=root/'precision_physical/summary.json'
    if precision_path.exists():
        px=load(root,'precision_physical/summary.json')
        lines+=['## What happens when the camera runs in full precision?','',
                'An analytic translation of a fixed image produces a 16.5° median quarter-pixel turn in original INERTIA under FP32, versus 76.7° for the same weights and image path under BF16 autocast. Raw DINO gives 93.3° in FP32. These calculations characterize finite perturbations, and cannot establish mathematical nondifferentiability.',
                '',
                'An independent physical confirmation used **40 newly generated starts** over 20 distinct instructions. Thirty starts came from 15 familiar instructions; ten starts came from five previously excluded LIBERO-10 instructions. All seven command branches returned eight actual simulator frames and robot states. Separate 240-source / 60-validation local-effect readers selected actions from desired endpoint images.',
                '',
                '| Original v1c compute | Forward goal choice | Excluded starts only | Native translation turn | Closure turn | Live camera latency |',
                '|---|---:|---:|---:|---:|---:|']
        for key,geo,title in [('native32','native32','FP32'),('nativebf','nativebf','BF16'),('native16','native16','FP16'),('headbf','headbf','BF16 heads only'),('backbonebf','backbonebf','BF16 backbone only')]:
            scheme=px['schemes'].get(key+'__'+key)
            if not scheme:continue
            gr=px['geometry']['by_precision'][geo]['mean'] if geo else None
            timing=px.get('runtime',{}).get('results',{}).get(key)
            e1=f'{gr[2][0]:.1f}°' if gr else '—';e2=f'{gr[1][0]:.1f}°' if gr else '—';ms=f"{timing['median_ms']:.2f} ms" if timing else '—'
            lines.append(f"| {title} | {percentage(scheme['forward']['all']['mean'][1][0])} | {percentage(scheme['forward']['excluded']['mean'][1][0])} | {e1} | {e2} | {ms} |")
        lines+=['','The higher precision preserved the measured geometric path and brought little change in physical endpoint selection. The output head and final feature rounding account for much of the angular distortion. Wall-clock timing includes 128-pixel camera resizing, host/device copies, full encoder, projection and return to CPU. On this RTX 4090 and batch size one, FP32 was faster than BF16 autocast.','']
        matched=root/'precision_physical/matched_camera.json'
        if matched.exists():
            lines+=['In a secondary equal-width, equal-metric comparison added after the precision results, source-whitened FP32 INERTIA selected the correct endpoint on 69.6% versus 42.9% for DINO. This gain was concentrated on familiar instructions (80.5% versus 44.8%). Both achieved 37.1% on the excluded starts. Each camera retained 17 × 32 principal coordinates.','']
    if (root/'offgrid/results.json').is_file():
        gr=load(root,'offgrid/results.json')
        lines+=['## Can the same camera model predict entirely new motion directions?','',
                'A distinct, registered off-grid experiment used 66 native starting states over 22 instructions (ten LIBERO-10 and twelve LIBERO-90, three initializations each). The 16 candidate motions have eight angles and two magnitudes never present in the 240 source starts. Independent source validation selected the local-neighborhood size. The requested outcome is one of the 16 endpoint images. This measures planar control transfer, separate from a seven-command source-like menu or completing a manipulation task. Random selection has 6.25% exact accuracy and 90° mean angular error.',
                '', '| Same FP32 camera and source reader | Coordinate metric | Exact goal, all 22 | Angular error | Hand error | LIBERO-10 exact | LIBERO-90 exact |','|---|---|---:|---:|---:|---:|---:|']
        for camera in ('dino','inertia'):
            for coordinates in ('white','native'):
                a=gr['metrics'][f'{camera}_{coordinates}_euclidean_t8__local']
                lines.append(f"| {camera.upper()} | {coordinates} | {percentage(a['all']['exact']['mean'])} | {a['all']['mean_degrees']['mean']:.1f}° | {a['all']['mean_tip_error_mm']['mean']:.2f} mm | {percentage(a['10']['exact']['mean'])} | {percentage(a['90']['exact']['mean'])} |")
        diff=gr['paired_inertia_minus_dino']['white_euclidean_t8__local']['all']['exact']
        lines+=['',f"The source-whitened primary difference for INERTIA versus DINO was {100*diff['mean']:+.1f} percentage points (paired 95% instruction interval {100*diff['paired_task_interval'][0]:+.1f} to {100*diff['paired_task_interval'][1]:+.1f}). Both retain exactly 17 × 32 projected coordinates. Four-tick comparisons, source-derived action metrics and explicitly privileged same-state references are available in [the off-grid results](offgrid/results.json).",'']
    motor=load(root,'pixel_actor/summary.json')
    if 'offline' in motor:
        lines+=['## Do boundaries receive useful credit from motor error?','',
                'Six matched continuation arms start with the same straightened DINO tail and competent ACT policy. Each takes the current image, measured gripper and arm state, previous applied command and instruction. All train the frame-local encoder, ACT and clock. Half also train the final DINO block. The stopped-credit arm removes the boundary gradient from the upstream state while retaining the action gradient. Native execution uses exactly two plans per complete 20-tick block.',
                '', '| Actor weights | Held-out adaptive MAE | Same weights fixed MAE | Image retention | Effective rank |', '|---|---:|---:|---:|---:|']
        for v,r in motor['offline']['policies'].items():
            lines.append(f"| {v} | {r['chosen']['mean']:.3f} | {r['fixed']['mean']:.3f} | {r['retention']['mean']:.3f} | {r['scene_rank']:.2f} |")
        lines+=['','One actor seed. Imitation errors use recorded expert observations and normalized action coordinates. Each native rollout instead feeds back the policy’s own latest command and camera.','']
    native=motor['native']
    if native['policies']:
        lines+=['## Closed-loop native placement','',f"{native['episodes']} completed native episodes use matching initial physics and camera fingerprints across conditions. Familiar cells combine six task instructions and two initializations each. Long-horizon cells combine two excluded task instructions and two initializations each.",
                '', '| Weights | Schedule | Familiar successes / 12 | Excluded successes / 4 |', '|---|---|---:|---:|']
        for v,ss in native['policies'].items():
            for s,a in ss.items():lines.append(f"| {v} | {s} | {a['familiar']['success']}/12 | {a['long']['success']}/4 |")
        lines+=['', 'The original competent actor is the legacy row. The initial row replaces its visual input with the true-pixel straightened camera before motor continuation. The native task counts are small; the paired wins and losses are available in the result archive.','']
    if (root/'closed_reach/verification.json').is_file():
        lines+=['## Repeated visual feedback on real simulator rollouts','']
        text=(root/'closed_reach/FINDINGS.md').read_text().splitlines()
        lines+=[*text[2:],'','[Inspect all 176 native goal replays](closed_reach/index.html) · [Native reach figure](closed_reach/closed_loop_reach.pdf)','']
    if (root/'confirm_reach/verification.json').is_file():
        lines+=['## Independent confirmation on the remaining 78 LIBERO-90 tasks','']
        text=(root/'confirm_reach/FINDINGS.md').read_text().splitlines()
        lines+=[*text[2:-1],'[Open the full camera goal confirmation](confirm_reach/index.html) · [Confirmed physical endpoints](confirm_reach/confirmation.pdf)','']
    lines+=['## Inspect the evidence','',
            '[Open interactive cameras, 3D embedding trajectories and native action replays](index.html) · [Two-command camera figure](two_command_planning.pdf) · [Coordinate geometry figure](whitening_changes_geometry.pdf)',
            '', '[Representation measurements](summary.json) · [Native-metric crossing](secondary.json) · [Measured midpoint intervention](feedback/summary.json) · [Physical actuator evidence](pixel_actor/summary.json) · [Checksum ledger](archive_check.json)']
    (root/'FINDINGS.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)

