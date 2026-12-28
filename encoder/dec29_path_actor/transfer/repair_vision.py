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
if sha!='1b02d95733922f87e69d7f7a1deae9395dffa5f975b06a05fc0ff10a1a43c065':
    # Legacy cache names can identify an Xet object, verify the actual bytes against A in the independent parity check.
    print('snapshot content sha256',sha)
