"""Draw the actual source camera, ordered plan and measured turn for the study architecture."""
import argparse
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from sklearn.decomposition import PCA
from study import ROOT,ARMS,record,digest

def build(split,preview=False):
    train=ROOT/'fit/release';base=ROOT/split/'release';folder=ROOT/'reader';folder.mkdir(exist_ok=True)
    with np.load(train/'compact.npz')as z:
        x=z['path'].reshape(-1,96)
    pca=PCA(n_components=3,svd_solver='full').fit(x)
    with np.load(base/'compact.npz')as z:
        ids=z['id'].copy();path=z['path'];xyz=pca.transform(path.reshape(-1,96)).reshape(-1,3,3)
        table={str(k):dict(p=pts.tolist(),bend=float(b),signed=float(s),rank=float(r),age=int(a))for k,pts,b,s,r,a in zip(ids,xyz,z['bend'],z['signed'],z['rank'],z['age'])}
    key=split+'-preview' if preview else split
    rows=json.loads((base/'cases.json').read_text());example=next((r for r in rows if r['strict'] and len(set(r['goals']))>1),next(r for r in rows if r['strict']))
    record(folder/(key+'-geometry.json'),dict(source_train_turns=len(x)//3,variance=pca.explained_variance_ratio_.tolist(),surfaces=table))
    (folder/(key+'-geometry.js')).write_text('const geometryData='+json.dumps(dict(variance=pca.explained_variance_ratio_.tolist(),surfaces=table),separators=(',',':'))+';')
    if split!='fit':return
    sel=example['id'];p=ROOT/split/'branches'/(sel+'_normal.npz')
    with np.load(p)as z:
        f=z['front'][-1];w=z['wrist'][-1];held=z['held'];age=int(z['age']);fork=int(z['fork']);task=str(z['task_name'])
    hues=['#485c5a','#268474','#ca6546','#a48e44','#4b77a7','#76629a'];names=['Normal','Half speed','Hold + query','Hold only','Query at +4','Query now']
    fig=plt.figure(figsize=(13,6.2),facecolor='white');fig.subplots_adjust(0,0,1,1)
    fig.text(.04,.93,'Where does care change the outcome?',fontsize=22,weight='bold',color='#20362f')
    fig.text(.04,.872,'One native decision. Identical physical history. Six independently executed futures.',fontsize=12,color='#344940')
    stages=[(.04,'1  Observe'),(.29,'2  Predict'),(.54,'3  Measure'),(.78,'4  Intervene')]
    for x0,label in stages:fig.text(x0,.77,label,fontsize=13,weight='bold',color='#20362f')
    for j,x0 in enumerate((.04,.145)):
        ax=fig.add_axes([x0,.54,.09,.18]);ax.imshow((f,w)[j]);ax.set_axis_off();fig.text(x0,.51,('External RGB','Wrist RGB')[j],fontsize=9)
    fig.text(.04,.42,'12 measured dual-camera states,\nrobot state, applied controls\nand language goal.',fontsize=10,va='top')
    ax=fig.add_axes([.29,.55,.18,.145]);im=ax.imshow(held.T,aspect='auto',interpolation='nearest',vmin=-1,vmax=1,cmap='RdBu_r');ax.axvline(age,color='#121b14',lw=1.8);ax.set_xticks([0,9,19]);ax.set_xticklabels([1,10,20],fontsize=8);ax.set_yticks([0,6]);ax.set_yticklabels(['arm','jaw'],fontsize=8)
    fig.text(.29,.42,'Frozen ACT issued a 20 × 7\ncommand sequence. The black\nline marks the current plan age.',fontsize=10,va='top')
    pts=np.asarray(table[sel]['p']);ax=fig.add_axes([.54,.55,.175,.165]);ax.plot(*pts[:,:2].T,'-o',color='#247b6b',lw=2.5);ax.set_xticks([]);ax.set_yticks([]);ax.set_xlabel('Common source PC1 / PC2',fontsize=8)
    fig.text(.54,.42,f'Mix measured history and plan,\nthen compare two tangents in\n96D. Bend here: {table[sel]["bend"]:.2f}.',fontsize=10,va='top')
    for i,(n,col,outcome)in enumerate(zip(names,hues,example['goals'])):
        fig.text(.78,.69-i*.048,'●',fontsize=12,color=col);fig.text(.803,.69-i*.048,n,fontsize=10);fig.text(.947,.69-i*.048,'✓'if outcome else '×',fontsize=12,color='#20583f'if outcome else '#983d23')
    fig.text(.78,.31,'Goal scored by LIBERO after\nall remaining physical controls.',fontsize=10,va='top')
    for start in (.244,.49,.731):
        fig.add_artist(FancyArrowPatch((start,.62),(start+.035,.62),transform=fig.transFigure,arrowstyle='-|>',mutation_scale=15,color='#82948b'))
    fig.text(.04,.15,task.capitalize(),fontsize=12,weight='bold');fig.text(.04,.09,f'Illustrative source event {sel}, native tick {fork}. First recorded source example with different terminal outcomes. Visual projection shows only two coordinates.',fontsize=9)
    stem='fork-design-preview'if preview else'fork-design'
    for ext in ('png','pdf'):fig.savefig(folder/(stem+'.'+ext),dpi=170,bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('split');p.add_argument('--preview',action='store_true');a=p.parse_args();build(a.split,a.preview)
