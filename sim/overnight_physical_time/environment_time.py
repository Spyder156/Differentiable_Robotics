"""Record reproducible execution versions without reading credentials or the process environment."""
import importlib.metadata,json,platform,subprocess,sys
from pathlib import Path
import torch
from protocol_time import sha

def main(root):
    versions={}
    for name in ('numpy','scipy','torch','transformers','safetensors','pillow'):
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:pass
    native=subprocess.run(['/workspace/sim/venv/bin/python','-c',
        "import sys,importlib.metadata as m,json; print(json.dumps(dict(python=sys.version,versions={n:m.version(n) for n in ['mujoco','robosuite','numpy','torch']})))"],capture_output=True,text=True)
    if native.returncode:
        native=subprocess.run(['/workspace/sim/venv/bin/python','-c','import sys, mujoco,robosuite,numpy,torch,json; print(json.dumps(dict(python=sys.version,mujoco=mujoco.__version__,robosuite=robosuite.__version__,numpy=numpy.__version__,torch=torch.__version__)))'],capture_output=True,text=True)
    props=torch.cuda.get_device_properties(0)
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,uuid','--format=csv,noheader'],text=True).strip()
    doc=dict(python=sys.version,packages=versions,platform=platform.platform(),device=props.name,device_memory_bytes=props.total_memory,gpu=gpu,cuda_build=torch.version.cuda,
             native_interpreter=native.stdout.strip(),native_version_probe_code=native.returncode,
             camera_checkpoint=sha(Path('/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt')),registered_protocol=sha(root/'protocol.json'),original_source_archive=(root/'fork_verified.sha256').read_text(),
             clocks={"source_demo_seconds_per_observation":.1,"native_seconds_per_control":.05},calibration="Source-only; original v1c, eight-padded bfloat16 image extraction; no target goal labels during fitting.")
    (root/'environment.json').write_text(json.dumps(doc,indent=2)+'\n')
if __name__=='__main__':main(Path(sys.argv[1]))
