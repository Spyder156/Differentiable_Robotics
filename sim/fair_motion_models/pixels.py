"""Serve synchronized source pixels from anonymous RAM on the original work pod."""
import argparse
import array
import hashlib
import io
import json
import mmap
import os
from pathlib import Path
import socket
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
import pyarrow.parquet as pq

SIZE=56
SOCKET='/tmp/fair_motion_rgb_v1.sock'
DESIGN=Path('/tmp/aktok_dualview_source_20261229/design.json')
SOURCE=Path('/workspace/aktok/data/libero_full/data')


def resize(image):
    return np.asarray(image.convert('RGB').resize((SIZE,SIZE),Image.Resampling.BICUBIC))


def location(row):
    eid=row['id']
    return SOURCE/f'chunk-{eid//1000:03d}'/f'episode_{eid:06d}.parquet'


def read(row):
    cols=['image','wrist_image','state','actions','timestamp','frame_index','episode_index','task_index']
    tab=pq.read_table(location(row),columns=cols,use_threads=False).to_pydict()
    n=len(tab['image'])
    assert tab['frame_index']==list(range(n)) and set(tab['episode_index'])=={row['id']} and set(tab['task_index'])=={row['task']}
    assert np.allclose(np.diff(tab['timestamp']),.1,atol=5e-5)
    images=np.empty((n,2,SIZE,SIZE,3),np.uint8)
    for c,name in enumerate(('image','wrist_image')):
        for t,o in enumerate(tab[name]):
            with Image.open(io.BytesIO(o['bytes'])) as im:images[t,c]=resize(im)
    return images,np.asarray(tab['state'],'f'),np.asarray(tab['actions'],'f')


def serve():
    meta=json.loads(DESIGN.read_text())['splits'];rows=[dict(**r,split=s)for s in ('train','validation')for r in meta[s]]
    assert len(rows)==1314 and set(r['task'] for r in rows)==set(range(10,40))
    size=[pq.ParquetFile(location(r)).metadata.num_rows for r in rows]
    n=sum(size);assert n==171996
    shapes=[((n,2,SIZE,SIZE,3),'uint8'),((n,8),'float32'),((n,7),'float32')]
    fds=[];mem=[];views=[]
    for shape,dtype in shapes:
        fd=os.memfd_create('fair-motion-source',flags=0);length=int(np.prod(shape))*np.dtype(dtype).itemsize
        os.ftruncate(fd,length);buf=mmap.mmap(fd,length,access=mmap.ACCESS_WRITE)
        fds.append(fd);mem.append(buf);views.append(np.ndarray(shape,dtype=dtype,buffer=buf))
    start=time.monotonic();dig=hashlib.sha256()
    # Bounded futures avoid accumulating full decoded episodes after worker completion.
    with ThreadPoolExecutor(max_workers=5) as pool:
        offset=0
        for j in range(0,len(rows),8):
            for i,(z,q,a) in enumerate(pool.map(read,rows[j:j+8]),j):
                assert len(z)==size[i];sl=slice(offset,offset+len(z));rows[i]['begin']=offset;rows[i]['length']=len(z)
                for view,v in zip(views,(z,q,a)):view[sl]=v
                for v in (z,q,a):dig.update(memoryview(v))
                offset+=len(z)
            if j%80==0:print('decoded',j,offset,round(time.monotonic()-start,1),flush=True)
    info=dict(shapes=shapes,rows=rows,sha256=dig.hexdigest(),design_sha256=hashlib.sha256(DESIGN.read_bytes()).hexdigest(),
              decode_seconds=time.monotonic()-start)
    header=json.dumps(info,separators=(',',':')).encode()
    srv=socket.socket(socket.AF_UNIX);srv.bind(SOCKET);srv.listen(5)
    print('READY',n,info['sha256'],flush=True)
    while True:
        conn,_=srv.accept()
        with conn:
            conn.sendmsg([len(header).to_bytes(8,'little')],[(socket.SOL_SOCKET,socket.SCM_RIGHTS,array.array('i',fds))]);conn.sendall(header)


def connect():
    client=socket.socket(socket.AF_UNIX);client.connect(SOCKET)
    with client:
        raw,aux,*_=client.recvmsg(8,socket.CMSG_SPACE(3*4));n=int.from_bytes(raw,'little')
        fds=array.array('i');fds.frombytes(aux[0][2]);assert len(fds)==3
        file=client.makefile('rb');header=json.loads(file.read(n));file.close()
    arrays=[]
    for fd,(shape,kind) in zip(fds,header['shapes']):
        mm=mmap.mmap(fd,0,access=mmap.ACCESS_COPY);os.close(fd);arrays.append(np.ndarray(shape,dtype=kind,buffer=mm))
    return header,arrays


if __name__=='__main__':
    serve()
