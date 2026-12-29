"""Read and return a tar stream in memory, avoiding large files on the simulator pod."""
import hashlib
import io
import sys
from pathlib import Path
import tarfile

import numpy as np
from PIL import Image
import torch
from grasp_state import Features


def main():
    torch.set_num_threads(2)
    cap=3*1024**3/torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(cap)
    ck=Path("/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt")
    cfg=Path(__file__).with_name("dinov2_base_config.json")
    model=Features(ck,cfg).cuda().eval()
    mean=torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None]
    print("checkpoint",hashlib.sha256(ck.read_bytes()).hexdigest(),file=sys.stderr,flush=True)
    with tarfile.open(fileobj=sys.stdin.buffer,mode="r|*") as source, tarfile.open(fileobj=sys.stdout.buffer,mode="w|") as dest, torch.inference_mode():
        for member in source:
            if not member.isfile(): continue
            with np.load(io.BytesIO(source.extractfile(member).read())) as f:
                rgb=f["rgb"]
            features=[]
            for i in range(0,len(rgb),8):
                images=[np.asarray(Image.fromarray(x).resize((224,224),Image.Resampling.BICUBIC)) for x in rgb[i:i+8]]
                n=len(images); images += [images[-1]]*(8-n)
                x=torch.from_numpy(np.stack(images)).permute(0,3,1,2).contiguous().cuda().float()/255
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    features.append(model((x-mean)/std)[:n].half().cpu().numpy())
            buf=io.BytesIO(); np.save(buf,np.concatenate(features));buf.seek(0)
            item=tarfile.TarInfo(Path(member.name).stem+".npy");item.size=buf.getbuffer().nbytes;dest.addfile(item,buf)
    print("peak CUDA bytes",torch.cuda.max_memory_reserved(),file=sys.stderr,flush=True)


if __name__=="__main__": main()
