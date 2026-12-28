"""Archive scientific code and pretrained-encoder identity without machine secrets."""
from pathlib import Path
from hashlib import sha256
import json,platform,subprocess,sys
import numpy as np
import torch
def digest(p):
 h=sha256()
 with p.open('rb')as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def collect(root):
 files=[]
 for known in ['code','source','gate_sources']:
  files.extend(p for p in (root/known).glob('*') if p.is_file())
 files.extend(root/p for p in ['relative.npz','direct.npz','locator.pt','adapted_locator.pt','gate_actor.json','actor_lock.json','actor_v2.json','gates/gate_lock.json','test_states/layout_receipt.json'])
 v1=Path('/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt')
 paths=sorted({p for p in files if p.exists()})
 dino=Path('/workspace/aktok/hf/hub/models--facebook--dinov2-base/snapshots')
 info=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,gpu=torch.cuda.get_device_name(0),
  native_python=subprocess.check_output(['/workspace/sim/venv/bin/python','-V'],text=True).strip(),
  encoder_v1c_sha256=digest(v1),dinov2_snapshots={p.name:{k.name:digest(k)for k in p.iterdir()if k.is_file()and k.suffix in ['.json','.safetensors','.bin']} for p in dino.glob('*') if p.is_dir()},
  local_sha256={str(p.relative_to(root)):digest(p)for p in paths})
 (root/'environment_receipt.json').write_text(json.dumps(info,indent=2))
if __name__=='__main__':collect(Path(sys.argv[1]))
