"""Hash the installed upstream implementation and scoped runtime that generated each study."""
import hashlib,importlib.metadata,inspect,platform
from pathlib import Path
import torch,torchvision
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from fit import R,dump,sha
def main():
    upstream={q.__name__:dict(module=q.__module__,path=inspect.getsourcefile(q),sha256=sha(Path(inspect.getsourcefile(q)))) for q in (ACTConfig,ACTPolicy)}
    scoped={}
    for sub in ('code','wide/code','followup/code','intermediate_timing/code','warm/code'):
        folder=R/sub
        scoped[sub]={p.name:sha(p) for p in sorted(folder.iterdir()) if p.is_file() and p.suffix in ('.py','.json','.sh')} if folder.is_dir() else {}
    dump(R/'profiles/runtime_provenance.json',dict(upstream=upstream,lerobot=importlib.metadata.version('lerobot'),torch=torch.__version__,
        torch_vision=torchvision.__version__,compiled_cuda=torch.version.cuda,python=platform.python_version(),training_hardware=torch.cuda.get_device_name(),
        pretrained_resnet18=False,source=sha(R/'registry/registration.json'),scoped_files=scoped))
if __name__=='__main__':main()
