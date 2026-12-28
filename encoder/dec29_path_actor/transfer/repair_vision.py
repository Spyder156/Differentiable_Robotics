"""Restore the archived DINO relative symlinks after RunPod tar extraction."""
import hashlib,json,os,sys
from pathlib import Path
base=Path('/workspace');source=Path(sys.argv[1])
for name,dest in json.loads(source.read_text()).items():
    if not name.startswith('aktok/hf/hub/models--facebook--dinov2-base/'):raise ValueError(name)
    p=base/name
    if not p.is_symlink():raise ValueError('Unexpected cache file '+str(p))
    prev=os.readlink(p)
    if prev==dest:continue
    if prev!='workspace/'+dest:raise ValueError('Unexpected archived link '+prev)
    temp=p.with_suffix('.linkpart');temp.symlink_to(dest);temp.replace(p)
for name in json.loads(source.read_text()):
    p=base/name
    if not p.is_file():raise ValueError('Missing DINO snapshot '+name)
snapshot=next((base/'aktok/hf/hub/models--facebook--dinov2-base/snapshots').glob('*/model.safetensors'))
sha=hashlib.sha256(snapshot.read_bytes()).hexdigest();print(sha)
if sha!='d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841':raise ValueError('DINO checkpoint differs from the verified original ACT input')
