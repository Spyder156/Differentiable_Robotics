"""Write individual file checksums and authenticated held-out envelopes after complete native endpoints."""
import hashlib,json,subprocess,time
from pathlib import Path
ROOT=Path('/workspace/attention_arrival')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    spec=json.loads((ROOT/'deployment.json').read_text())
    n=sum(len(g['cases'])*len(spec['arms'][g['split']]) for g in spec['groups'])
    finished=set()
    while len(finished)<n:
        for split in ('test','validation','fit'):
            for src in (ROOT/'outputs'/split).glob('*.npz'):
                k=(split,src.name)
                if k in finished:continue
                receipt=ROOT/'hashes'/split/(src.stem+'.json')
                if receipt.exists():finished.add(k);continue
                rec=dict(raw_sha256=digest(src),bytes=src.stat().st_size)
                if split=='test':
                    dest=ROOT/'sealed/test'/(src.name+'.cms');dest.parent.mkdir(exist_ok=True,parents=True)
                    tmp=dest.with_suffix('.part')
                    subprocess.run(['openssl','cms','-encrypt','-binary','-aes-256-gcm','-in',str(src),'-out',str(tmp),'-outform','DER',str(ROOT/'recipient.pem')],check=True)
                    tmp.replace(dest);rec['cipher_sha256']=digest(dest)
                receipt.parent.mkdir(exist_ok=True,parents=True);tmp=receipt.with_suffix('.part')
                tmp.write_text(json.dumps(rec)+'\n');tmp.replace(receipt);finished.add(k)
        if len(finished)<n:time.sleep(5)
    (ROOT/'seals.complete').touch()
if __name__=='__main__':main()
