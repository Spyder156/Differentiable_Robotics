"""Read a bounded source-only parity sample from the archived demonstration pixels."""
import io,json,sys
from pathlib import Path
import numpy as np
base=Path('/workspace/aktok')
episodes={e['ep']:e for e in json.loads((base/'frames224/index.json').read_text())}
source=json.loads((base/'multichunk/cache/manifest.json').read_text())['splits']['train']
mm=np.load(base/'frames224/all_img.npy',mmap_mode='r')
rgb=[];expected=[]
for row in source[:4]:
    e=episodes[row['id']]
    with np.load(base/'encoder_v1c/features_all'/row['file']) as f:
        for t in [2,e['T']//3,e['T']//2,e['T']-3]:
            rgb.append(mm[e['start']+t]);expected.append(f['trained'][t])
b=io.BytesIO();np.savez_compressed(b,rgb=rgb,expected=expected);sys.stdout.buffer.write(b.getvalue())
