"""Download public, generation-pinned OpenPI artifacts and verify GCS CRC32C."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import base64
import json
from pathlib import Path
from urllib.parse import quote
import google_crc32c
import requests

root=Path('/workspace/aktok/multichunk/foundation/assets')
root.mkdir(parents=True, exist_ok=True)
base='https://storage.googleapis.com'
prefix='checkpoints/pi05_libero/'
token_url=base+'/big_vision/paligemma_tokenizer.model'
response=requests.get(token_url,timeout=60);response.raise_for_status()
out=root/'openpi-cache/big_vision/paligemma_tokenizer.model'
out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes(response.content)
(root/'tokenizer.json').write_text(json.dumps(dict(url=token_url,sha256=sha256(response.content).hexdigest(),size=len(response.content)),indent=2))
q={'prefix':prefix,'fields':'items(name,size,crc32c,generation),nextPageToken'}
objects=[]
while True:
    resp=requests.get(base+'/storage/v1/b/openpi-assets/o',params=q,timeout=60);resp.raise_for_status();data=resp.json()
    objects.extend(j for j in data.get('items',[]) if not j['name'].endswith('/'))
    if 'nextPageToken' not in data:break
    q['pageToken']=data['nextPageToken']
(root/'gcs_objects.json').write_text(json.dumps(objects,indent=2))

def matches(path, meta):
    if not path.is_file() or path.stat().st_size!=int(meta['size']):return False
    crc=google_crc32c.Checksum()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):crc.update(block)
    return base64.b64encode(crc.digest()).decode()==meta['crc32c']

def fetch(j):
    p=root/'pi05_libero'/j['name'][len(prefix):]
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.part')
    if matches(p,j):return
    if not matches(tmp,j):
        url=base+'/openpi-assets/'+quote(j['name'],safe='/')
        with requests.get(url,params={'generation':j['generation']},stream=True,timeout=(30,120)) as resp:
            resp.raise_for_status()
            with tmp.open('wb') as f:
                for b in resp.iter_content(8<<20):f.write(b)
        if not matches(tmp,j):raise ValueError('GCS CRC32C verification failed '+str(p))
    tmp.replace(p)

with ThreadPoolExecutor(max_workers=5) as pool:
    for i,_ in enumerate(pool.map(fetch,objects)):print('verified',i+1,flush=True)
(root/'download.complete').write_text(str(len(objects))+'\n')
