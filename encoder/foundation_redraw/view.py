"""Visualize physically identical demonstrations and the motor's independent cut-cost curves."""
import argparse
import base64
import io
import json
from pathlib import Path
from shutil import copy2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from collect import image


def jpeg(im):
    buf=io.BytesIO();Image.fromarray(im).resize((192,192),Image.Resampling.BILINEAR).save(buf,format='JPEG',quality=77)
    return base64.b64encode(buf.getvalue()).decode('ascii')


def make_figure(root,info,report,records):
    fig=plt.figure(figsize=(11.6,8.0),layout='constrained');grid=fig.add_gridspec(3,4,height_ratios=[1,1.1,.95])
    case=records[0];colors=['#1d5263','#c47538','#5a8d72']
    for j,t in enumerate([0,1,3,5]):
        ax=fig.add_subplot(grid[0,j]);ax.imshow(Image.open(io.BytesIO(base64.b64decode(case['front'][t]))));ax.set_xticks([]);ax.set_yticks([])
        ax.set_title(('A    ' if j==0 else '')+f'Expert tick {info["query_offsets"][t]}',fontsize=10,loc='left')
    ax=fig.add_subplot(grid[1,:2]);x=np.arange(6,11)
    for j,v in enumerate(case['cost']):
        ax.plot(x,v,color=colors[j],marker='o',label=['Original noise','Redraw 1','Redraw 2'][j]);k=np.argmin(v);ax.plot(x[k],v[k],marker='D',color=colors[j],ms=9)
    ax.set_title('B    Same robot observations, three public motor draws',loc='left',fontsize=11);ax.set_xlabel('Second real plan at command');ax.set_ylabel('Normalized command error');ax.set_xticks(x);ax.legend(frameon=False,fontsize=8)
    ax=fig.add_subplot(grid[1,2:]);conf=np.array(report['oracle']['marginals']['confusion_both_redraws']);d=conf.sum(1,keepdims=True)
    freq=np.divide(conf,d,out=np.zeros_like(conf,dtype=float),where=d>0);im=ax.imshow(freq,cmap='viridis',vmin=0,vmax=1,origin='lower',extent=[5.5,10.5,5.5,10.5],aspect='auto')
    ax.set_xticks(x);ax.set_yticks(x);ax.set_xlabel('Independent best cut');ax.set_ylabel('Original best cut');ax.set_title('C    Does the hindsight winner repeat?',loc='left',fontsize=11);fig.colorbar(im,ax=ax,pad=.015,label='Fraction of original row')
    ax=fig.add_subplot(grid[2,:2]);oracle=report['oracle'];alt=oracle['independent_gain_from_original_winner'];ori=oracle['original_within_draw_gain'];two=oracle['double_draw_training_gain']
    yy=[0,1,2]
    for k,q in enumerate([ori,alt,two]):
        lo,hi=q['task95'];v=q['estimate'];ax.errorbar(v,k,xerr=[[max(0,v-lo)],[max(0,hi-v)]],fmt='o',color=colors[k],capsize=4)
    ax.axvline(0,color='#899998',lw=.8);ax.set_yticks(yy,['Hindsight, same draw','One draw → fresh draw','Two draws → fresh draw']);ax.invert_yaxis();ax.set_xlabel('Cost saved relative to fixed eight');ax.set_title('D    Does the oracle advantage transfer?',loc='left',fontsize=11)
    ax=fig.add_subplot(grid[2,2:]);cr=json.loads((root/'crossed_results.json').read_text());m=cr['replacing_components']
    for j,k in enumerate(['only_initial','only_replacement','both']):
        val=m[k]['fraction_of_original_gain'];v=val['estimate'];lo,hi=val['task95'];ax.errorbar(v,j,xerr=[[max(0,v-lo)],[max(0,hi-v)]],fmt='o',color=colors[j],capsize=4)
    ax.axvline(0,color='#899998',lw=.8);ax.set_yticks(yy,['First plan redrawn','Replacement redrawn','Both redrawn']);ax.invert_yaxis();ax.set_xlabel('Fraction of original oracle advantage retained');ax.set_title('E    Which plan changes the label?',loc='left',fontsize=11)
    fig.suptitle('Do hindsight timing labels survive new π0.5 action samples?',x=.02,ha='left',fontsize=17,weight='bold')
    fig.supxlabel(f'A–B: first of 200 preregistered held-out windows, episode {case["episode"]} at frame {case["frame"]}. Diamonds mark the minimum on each realized curve.\nC–E: ten tasks, twenty windows per task, three real noise pairs per window. Intervals resample tasks and retain both independent draws.',fontsize=9,ha='left',x=.02)
    for fmt in ('pdf','svg','png'):fig.savefig(root/f'noise_audit.{fmt}',dpi=165,facecolor='white')
    plt.close(fig)


def run(root):
    info=json.loads((root/'registration.json').read_text());report=json.loads((root/'results.json').read_text());cross=json.loads((root/'crossed_results.json').read_text())
    costs=np.load(root/'paired_costs.npz')['cost'];mix=np.load(root/'crossed_costs.npz')['cost'];records=[]
    for i,r in enumerate(info['windows']):
        with np.load(root/'windows'/(r['name']+'.npz')) as w:
            records.append(dict(name=r['name'],episode=r['episode'],frame=r['frame'],task=r['task'],instruction=str(w['task']),
                                front=[jpeg(image(w,'front',j)) for j in range(6)],wrist=[jpeg(image(w,'wrist',j)) for j in range(6)],
                                cost=costs[:,i].tolist(),cross=mix[i].tolist(),heads={k:6+v[i] for k,v in info['selections'].items()}))
    screen=dict(oracle=report['oracle'],heads=report['heads'],cross=cross,records=records,offsets=info['query_offsets'])
    (root/'evidence.js').write_text('window.evidence='+json.dumps(screen,separators=(',',':'))+';')
    copy2(Path(__file__).with_name('redraw.html'),root/'index.html');make_figure(root,info,report,records)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);args=p.parse_args();run(args.root)

