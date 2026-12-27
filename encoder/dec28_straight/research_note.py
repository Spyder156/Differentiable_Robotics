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
    lines+=['## Inspect the evidence','',
            '[Open interactive cameras, 3D embedding trajectories and native action replays](index.html) · [Two-command camera figure](two_command_planning.pdf) · [Coordinate geometry figure](whitening_changes_geometry.pdf)',
            '', '[Representation measurements](summary.json) · [Native-metric crossing](secondary.json) · [Measured midpoint intervention](feedback/summary.json) · [Physical actuator evidence](pixel_actor/summary.json) · [Checksum ledger](archive_check.json)']
    (root/'FINDINGS.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)

