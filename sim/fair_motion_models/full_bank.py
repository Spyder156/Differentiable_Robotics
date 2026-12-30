"""Decode genuine 112-pixel source images on demand without duplicating the corpus."""
from functools import lru_cache
from io import BytesIO
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from bank import Bank
from pixels import location


class FullBank(Bank):
    side=112
    def __init__(self):
        super().__init__()
        self.rows=self.header['rows'];self.ends=np.asarray([r['begin']+r['length'] for r in self.rows]);assert np.all(np.diff(self.ends)>0)

    @lru_cache(maxsize=3)
    def compressed(self,i):
        row=self.rows[i];t=pq.read_table(location(row),columns=['image','wrist_image','episode_index','frame_index'],use_threads=False).to_pydict()
        assert set(t['episode_index'])=={row['id']} and t['frame_index']==list(range(row['length']))
        return t['image'],t['wrist_image']

    def rgb(self,idx):
        flat=idx.detach().cpu().numpy().reshape(-1);unique,inverse=np.unique(flat,return_inverse=True)
        ei=np.searchsorted(self.ends,unique,side='right');out=np.empty((len(unique),2,self.side,self.side,3),dtype=np.uint8)
        for e in np.unique(ei):
            streams=self.compressed(int(e));begin=self.rows[int(e)]['begin']
            for j in np.nonzero(ei==e)[0]:
                for v,images in enumerate(streams):
                    buf=images[unique[j]-begin]['bytes']
                    with Image.open(BytesIO(buf)) as im:
                        out[j,v]=np.asarray(im.convert('RGB').resize((self.side,self.side),Image.Resampling.BICUBIC))
        return torch.from_numpy(out[inverse].reshape(*idx.shape,2,self.side,self.side,3)).cuda()
