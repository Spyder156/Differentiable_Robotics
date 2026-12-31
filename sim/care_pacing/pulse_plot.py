"""Physical displacement over the identical first four treated controls."""
from pathlib import Path
import json
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from first_pulse import measure
from register import ROOT


def chart(group):
    measure(group);doc=json.loads((ROOT/(group+'_first_pulse.json')).read_text())
    rows=[r for r in doc['rows']if r['all_equal']];modes=('normal','slow','hold');colors=['#236485','#15906f','#a05d28']
    values=np.array([[r['data'][k]['millimetres']for k in modes]for r in rows]);fig,ax=plt.subplots(figsize=(6.7,4.1),layout='constrained')
    for v in values:ax.plot(range(3),v,c='#84969d',alpha=.17,lw=.8)
    for j,k in enumerate(modes):
        ax.scatter(np.full(len(rows),j)+np.linspace(-.045,.045,len(rows)),values[:,j],s=9,c=colors[j],alpha=.46)
        median=np.median(values[:,j]);ax.plot([j-.18,j+.18],[median]*2,lw=3.7,color=colors[j]);ax.annotate(f'{median:.1f} mm',(j+.18,median),xytext=(2,2),textcoords='offset points',fontsize=9)
    ax.set_xticks(range(3),['Normal phase','Half phase','Held phase']);ax.set_xlim(-.23,2.54);ax.set_ylim(bottom=0)
    ax.set_ylabel('Measured end-effector displacement (mm)');ax.set_title(f'Four control ticks from matched physics · {len(rows)}/{doc["n"]} exact starts')
    ax.spines[['top','right']].set_visible(False);fig.savefig(ROOT/(group+'_first_pulse.png'),dpi=170);plt.close(fig)

if __name__=='__main__':
    chart('calibration')
    while not(ROOT/'constant/collected.json').is_file():time.sleep(14)
    chart('final')
