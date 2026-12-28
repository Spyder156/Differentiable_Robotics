"""Free only receipt-backed native spool files once both remote and HDD bytes match."""
import argparse,hashlib,json,re,subprocess,time
from pathlib import Path


REMOTE="""import sys,json,hashlib,os,re
from pathlib import Path
job=sys.argv[1]
assert job in ('continuity_grip','continuity_approach','continuity_pose','continuity_reference','continuity_shift')
r=Path('/tmp')/job
d=r/'drained';d.mkdir(exist_ok=True)
for item in json.load(sys.stdin):
 name=item['file'];assert re.fullmatch(r'[A-Za-z0-9_]+\\.npz',name)
 p=r/'outbox'/name
 if not p.is_file():continue
 rec=json.loads((r/'receipts'/(p.stem+'.json')).read_text());assert rec==item
 h=hashlib.sha256()
 with p.open('rb') as stream:
  for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
 assert h.hexdigest()==rec['sha256'] and p.stat().st_size==rec['size']
 dst=d/(p.stem+'.json');tmp=dst.with_suffix('.part');tmp.write_text(json.dumps(rec));tmp.replace(dst)
 p.unlink()
"""


def stream(h,name,total):
    root=h/name;ssh=["ssh","-o","BatchMode=yes","-o","ConnectTimeout=12","-o","ServerAliveInterval=8","-i",str(Path.home()/".runpod/ssh/runpodctl-ssh-key"),"-p","28201","root@213.173.110.156"]
    seen=set();saved=root/"drained";saved.mkdir(exist_ok=True,parents=True)
    while len(seen)<total:
        todo=[]
        for f in sorted((root/"receipts").glob("*.json")):
            if f.name in seen:continue
            item=json.loads(f.read_text());p=root/"native"/item["file"]
            if not p.exists() or p.stat().st_size!=item["size"]:continue
            with p.open("rb") as src:
                if hashlib.file_digest(src,"sha256").hexdigest()!=item["sha256"]:raise ValueError(f)
            todo.append(item)
        if todo:
            import shlex
            proc=subprocess.run(ssh+["python -c "+shlex.quote(REMOTE)+" "+shlex.quote(name)],input=json.dumps(todo),text=True)
            if not proc.returncode:
                for item in todo:
                    fname=Path(item["file"]).with_suffix(".json").name
                    (saved/fname).write_text(json.dumps(item));seen.add(fname)
        if len(seen)<total:time.sleep(12)


if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("h",type=Path);a.add_argument("name",choices=("continuity_grip","continuity_approach","continuity_pose","continuity_reference","continuity_shift"));a.add_argument("total",type=int)
    v=a.parse_args();stream(v.h,v.name,v.total)
