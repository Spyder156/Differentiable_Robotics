"""Show where true geometric evidence and hard timing limits committed real plans."""
import argparse
from copy import copy
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

from clock import Clock

COLORS = {'Requested': '#007465', 'Required': '#c27131', 'Interval start': '#344956'}


def decisions(scores, actions, threshold):
    clock = Clock('geometry', threshold)
    previous = np.zeros(7, np.float32)
    starts = []
    for t, score in enumerate(scores):
        required = copy(clock).tick(t, previous, -np.inf)
        if clock.tick(t, previous, float(score)):
            why = 'Interval start' if t % 32 == 0 else 'Required' if required else 'Requested'
            starts.append((t, why))
        previous = actions[t]
    return starts


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    root = p.parse_args().root
    arm = root / 'native/wave2/geometry'
    stem = 'goal_t04_i39'
    row = json.loads((arm / (stem + '.json')).read_text())
    threshold = json.loads((root / 'clock_models/geometry_s11.json').read_text())['threshold']
    with np.load(arm / (stem + '.npz')) as d:
        starts = decisions(d['score'], d['action'], threshold)
        if [t for t, _ in starts] != row['cut_steps']:
            raise ValueError('Trace and gate differ')
        frames = dict(zip(d['frame_steps'], d['rgb']))
        wrists = dict(zip(d['frame_steps'], d['wrist']))
    fig = plt.figure(figsize=(12, 6.8), facecolor='white', layout='constrained')
    gs = fig.add_gridspec(5, 6, height_ratios=[.46, 1.1, 1.1, .85, .42])
    top = fig.add_subplot(gs[0, :]); top.axis('off')
    top.text(0, .75, 'When the learned geometry can choose', fontsize=21, weight='bold', color='#163638')
    top.text(0, .15, 'LIBERO Goal  ·  Put the bowl on top of the cabinet  ·  Native start 39', fontsize=12, color='#486060')
    chosen = [24, 32, 40, 48, 64, row['steps']]
    for j, t in enumerate(chosen):
        for i, camera in enumerate([frames, wrists]):
            ax = fig.add_subplot(gs[1+i, j])
            ax.imshow(camera[t]); ax.set_xticks([]); ax.set_yticks([])
            for side in ax.spines.values(): side.set_visible(False)
            if i == 0:
                ax.set_title(f'Step {t}' + (' · goal' if t == row['steps'] else ''), loc='left', fontsize=10)
            if j == 0:
                ax.set_ylabel(['External', 'Wrist'][i], fontsize=11)
    ax = fig.add_subplot(gs[3, :]); ax.set_ylim(-.07, 1.13); ax.set_yticks([])
    ax.set_xlim(-1, row['steps']+1)
    for i, (t, why) in enumerate(starts):
        end = starts[i+1][0] if i+1 < len(starts) else row['steps']
        ax.add_patch(Rectangle((t, .22), end-t, .18, facecolor=['#d4e7e3', '#b8d6d0'][i%2], edgecolor='white'))
        ax.vlines(t, .17, .68, color=COLORS[why], linewidth=2.3)
        ax.scatter(t, .69, s=36, color=COLORS[why], zorder=3)
        ax.text(t, .82, str(t), fontsize=9, ha='center', color=COLORS[why])
    ax.set_xticks(np.arange(0, row['steps']+1, 8)); ax.set_xlabel('Applied simulator controls', fontsize=10)
    for side in ['top', 'right', 'left']: ax.spines[side].set_visible(False)
    legend = [Line2D([0], [0], marker='o', color=c, lw=0, label=k) for k,c in COLORS.items()]
    ax.legend(handles=legend, loc='upper center', bbox_to_anchor=(.5,1.4), ncols=3, frameon=False, fontsize=9)
    caption=fig.add_subplot(gs[4,:]);caption.axis('off')
    caption.text(0,.79,'Each marker is a new ten-action π0.5 plan. The green markers are launches where another control from the same plan remained legal.',fontsize=10)
    caption.text(0,.12,'Orange markers reflect the 5–10 action limit or remaining quota. Dark markers start each four-query, 32-control interval.',fontsize=10)
    out = root / 'analysis'
    for suffix in ['png', 'pdf']:
        fig.savefig(out / ('clock_decisions.'+suffix), dpi=160, bbox_inches='tight')
    plt.close(fig)
    print(starts)


if __name__ == '__main__':
    main()
