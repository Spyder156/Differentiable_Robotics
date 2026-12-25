"""Show actual synchronized training views and a preselected native arm/jaw/camera fork."""
import base64
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from camera import ROOT,shifted
from encode_views import FrozenCameras


def as_jpeg(arr):
    stream=io.BytesIO()
    Image.fromarray(arr).save(stream,format='JPEG',quality=78)
    return base64.b64encode(stream.getvalue()).decode('ascii')


def render():
    cams=FrozenCameras()
    folder=ROOT/'physical/fresh_episodes'
    summary=json.loads((ROOT/'physical/fresh_summary.json').read_text())
    report=json.loads((ROOT/'physical/fresh_report.json').read_text())
    metadata={s['key']:s for s in report['scenes']}
    names=list(cams.models);selected=['original192','single_s11','synchronized_s11']
    source=[]
    for f in sorted(ROOT.glob('train_example*.npz')):
        with np.load(f) as z:
            source.append(dict(id=int(z['episode']),ts=z['t'].tolist(),
                               exo=[as_jpeg(x) for x in z['exo'].reshape(-1,224,224,3)],
                               wrist=[as_jpeg(x) for x in z['wrist'].reshape(-1,224,224,3)]))
    data=[];fig_record=None
    for path in sorted(folder.glob('*.npz')):
        with np.load(path) as rec:
            images=np.stack([rec['hold'],rec['close'],rec['translate'],np.stack([shifted(im,1,0) for im in rec['hold']])])
        encoded=cams(images.reshape(-1,224,224,3)).astype(np.float32).reshape(len(names),4,8,192)
        arrays=encoded-encoded[:,:1]
        patch=np.linalg.norm(arrays[:,:,:,64:].reshape(len(names),4,8,4,4,8),axis=-1)
        scales=np.percentile(patch[[names.index(n) for n in selected],1:],95,axis=None).clip(1e-6)
        entry=dict(name=path.stem,physical=metadata[path.stem]['physical'],
                   frames=[[as_jpeg(im) for im in arm] for arm in images],
                   heat={name:np.round(np.clip(patch[names.index(name)]/scales,0,1),3).tolist() for name in selected},
                   ratio={name:metadata[path.stem]['methods'][name]['ratio'] for name in selected})
        data.append(entry)
        if fig_record is None:fig_record=(images,patch,scales)
    (ROOT/'viewer.js').write_text('window.evidence = '+json.dumps(dict(source=source,scenes=data,summary=summary),separators=(',',':'))+';')
    template=Path(__file__).with_name('views.html')
    (ROOT/'index.html').write_text(template.read_text())
    images,patch,scale=fig_record
    with np.load(ROOT/'train_example0.npz') as z:
        exo=z['exo'][0,0];wrist=z['wrist'][0,0];eid=int(z['episode']);tick=int(z['t'][0])
    fig=plt.figure(figsize=(11,8.7),layout='constrained');grid=fig.add_gridspec(3,4,height_ratios=[1,1,.88])
    def show(ax,image,title):
        ax.imshow(image);ax.set_xticks([]);ax.set_yticks([]);ax.set_title(title,loc='left',fontsize=10)
    show(fig.add_subplot(grid[0,0]),exo,'A    Exterior student input')
    show(fig.add_subplot(grid[0,1]),wrist,'Paired wrist teacher input')
    ax=fig.add_subplot(grid[0,2:]);ax.axis('off')
    ax.text(0,.90,f'Expert episode {eid}  ·  frame {tick}',transform=ax.transAxes,fontsize=13,weight='semibold')
    ax.text(0,.69,'One exterior camera at deployment',transform=ax.transAxes,fontsize=11)
    ax.text(0,.53,'Training matches synchronized view content and changes,\npredicts applied controls and measured displacement,\nand preserves DINO features under image translation.',transform=ax.transAxes,fontsize=10,va='top',linespacing=1.55)
    titles=['B    Native hold','Close the jaw','Translate the arm','Hold image shifted 1 px']
    for j,title in enumerate(titles):show(fig.add_subplot(grid[1,j]),images[j,-1],title)
    for j,(name,title) in enumerate(zip(selected,['C    Original DINO, 192-D','Single-view encoder','Synchronized wrist encoder'])):
        ax=fig.add_subplot(grid[2,j]);show(ax,images[1,-1],title)
        ax.imshow(np.clip(patch[names.index(name),1,-1]/scale,0,1),extent=[-.5,223.5,223.5,-.5],cmap='magma',interpolation='nearest',alpha=.57,vmin=0,vmax=1)
    ax=fig.add_subplot(grid[2,3]);ax.axis('off')
    ax.text(0,.87,'Jaw response / 1 px',fontsize=11,weight='semibold',transform=ax.transAxes)
    values=summary['table'];ax.text(0,.70,'Fresh 16-scene medians\n\n'+'\n'.join(f'{s}   {values[k]["median_tick8_ratio"][0]:.3f}' for k,s in [('single','Single view'),('synchronized','Paired wrist'),('shuffled','Shuffled wrist')]),fontsize=10,linespacing=1.4,va='top',transform=ax.transAxes)
    fig.suptitle('Privileged wrist supervision for an exterior camera encoder',x=.02,ha='left',fontsize=17,weight='semibold')
    fig.supxlabel('B–C: first predeclared fresh scene, native task 10/1, initial state 18. Row C shows 4×4 patch-indexed output change\nunder jaw closure versus hold, at the eighth command. All three overlays share a scene-level color scale. Class-token channels are excluded.',fontsize=9,x=.02,ha='left')
    for fmt in ('png','pdf','svg'):fig.savefig(ROOT/f'paired_camera.{fmt}',dpi=170,facecolor='white')
    plt.close(fig)


if __name__=='__main__':render()

