"""Generate an offline scrubber and figure from the matching physical camera frames."""
import argparse,base64,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def report(root):
    ex=json.loads((root/'example/example.json').read_text());summary=json.loads((root/'summary.json').read_text())
    d=json.loads((root/'diagnostics.json').read_text())
    fig=plt.figure(figsize=(12,7),layout='constrained');gs=fig.add_gridspec(3,4,height_ratios=[1,.92,.92])
    example=root/'example';ts=ex['frames'];n=ex['ticks']
    for k,j in enumerate(np.linspace(0,len(ts)-1,4,dtype=int)):
        ax=fig.add_subplot(gs[0,k]);t=ts[j];ax.imshow(Image.open(example/f'frame_{t:03d}.jpg'));ax.set_title(f'Expert control {t}',loc='left');ax.axis('off')
    for k,variant in enumerate(['raw_spatial','raw_transfer','ema_transfer','inertia_transfer']):
        ax=fig.add_subplot(gs[1:,k],projection='3d');y=np.array(ex['models'][variant]['coords'])
        ax.plot(*y.T,color='#b6bec0',lw=1);ax.scatter(*y[::3].T,c=np.arange(len(y))[::3],s=9,cmap='viridis')
        ax.set_title(variant.replace('_',' · '),fontsize=10);ax.tick_params(labelsize=7)
    fig.suptitle('One expert trajectory viewed through four trained action representations',fontsize=16)
    fig.supxlabel('Each panel uses its own three source-fitted PCA axes. Color runs from early (purple) to late (yellow). The camera and commands are identical.',fontsize=10)
    fig.savefig(root/'representation.pdf');plt.close(fig)
    ex['images']=[base64.b64encode((example/f'frame_{t:03d}.jpg').read_bytes()).decode() for t in ts]
    correction=json.loads((root/'correction/summary.json').read_text()) if (root/'correction/summary.json').exists() else None
    native=(root/'native.html').is_file()
    unified=json.loads((root/'unified/summary.json').read_text()) if (root/'unified/summary.json').is_file() else None
    widths=json.loads((root/'hidden_width/summary.json').read_text()) if (root/'hidden_width/summary.json').is_file() else None
    pixel=json.loads((root/'pixel/results.json').read_text()) if (root/'pixel/results.json').exists() else None
    webpage=Path(__file__).with_name('example.html').read_text()
    (root/'index.html').write_text(webpage.replace('/*PACK*/null',json.dumps(dict(example=ex,summary=summary,diag=d,correction=correction,pixel=pixel,native=native,fork=(root/'fork.html').exists(),unified=unified,widths=widths),separators=(',',':'))))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);report(p.parse_args().root)

