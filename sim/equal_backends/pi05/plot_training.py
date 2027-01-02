"""Plot measured training cost and independent observations at common full-size checkpoints."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot(folder):
    report = json.loads((folder / 'training_summary.json').read_text())
    tiers = report['qualified_common_updates']
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.8), layout='constrained')
    palette = {'stock': '#2b6892', 'turn': '#c15b37'}
    for mode, title in [('stock', 'Original π0.5'), ('turn', 'History + signed turn')]:
        table = report['modes'][mode]
        color = palette[mode]
        x = np.array([table[str(s)]['examples'] for s in tiers])
        secs = [table[str(s)]['measured_train_gpu_seconds'] for s in tiers]
        flow = [table[str(s)]['validation_flow_mean'] for s in tiers]
        axs[0].plot(x, secs, 'o-', color=color, label=title)
        axs[1].plot(x, flow, 'o-', color=color)
        audits = [(s, table[str(s)]['source_action_error']) for s in tiers if 'source_action_error' in table[str(s)]]
        if audits:
            axs[2].plot([table[str(s)]['examples'] for s,_ in audits], [r['arm_mae'] for _,r in audits], 'o-', color=color)
    axs[0].set_ylabel('Synchronized optimizer time (s)')
    axs[1].set_ylabel('Flow loss on fixed validation draws')
    axs[2].set_ylabel('Mean absolute command error')
    axs[0].legend(frameon=False)
    for ax, title in zip(axs,['Training cost','Source validation','Six arm coordinates, 54 episodes']):
        ax.set_title(title, loc='left', fontsize=10, weight='bold')
        ax.set_xlabel('Supervised source windows')
        ax.grid(axis='y',alpha=.2)
        ax.spines[['top','right']].set_visible(False)
        if len(tiers)>2:
            ax.set_xscale('symlog',linthresh=16)
    fig.suptitle('Full-size π0.5 from matched random initialization', fontsize=13, weight='bold')
    for ext in ('png','pdf'):
        fig.savefig(folder / f'training.{ext}', dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path)
    plot(p.parse_args().folder)
