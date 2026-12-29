"""Remove only this study's remotely staged scratch copies after comparing every HDD digest."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def clean(base,section):
    work="/tmp/aktok_recovery_sensors_20261229"
    allowed={"third":"third","early":"early","timing":"timing","readouts":"fits"}
    local=base/"sensor_readout"/allowed[section]
    approved={"source.npz","new.npz","reference.pt","third_protocol.json","early_protocol.json","timing_protocol.json","audit.json","decisions.json","dual.npz","predictions.json"}
    manifest={p.name:sha(p) for p in local.iterdir() if p.is_file() and (p.name in approved or p.suffix==".pt")}
    assert manifest
    remote="""import hashlib,json,sys
from pathlib import Path
manifest=json.load(sys.stdin); root=Path.cwd()
assert str(root) in ('/tmp/aktok_recovery_sensors_20261229/third','/tmp/aktok_recovery_sensors_20261229/early','/tmp/aktok_recovery_sensors_20261229/timing','/tmp/aktok_recovery_sensors_20261229/readouts')
items=[]
for p in root.iterdir():
 if p.is_file() and p.name in manifest:
  assert hashlib.sha256(p.read_bytes()).hexdigest()==manifest[p.name],p
  items.append(p)
size=sum(p.stat().st_size for p in items)
for p in items:p.unlink()
print(json.dumps(dict(verified_files=[p.name for p in items],reclaimed_bytes=size)))
"""
    import shlex
    ssh=["ssh","-o","BatchMode=yes","-o","ConnectTimeout=12","-i",str(Path.home()/".runpod/ssh/runpodctl-ssh-key"),"-p","28201","root@213.173.110.156"]
    result=subprocess.run(ssh+[f"cd {work}/{section} && python -c {shlex.quote(remote)}"],input=json.dumps(manifest),text=True,
                          stdout=subprocess.PIPE,check=True)
    receipt=json.loads(result.stdout);print(receipt["reclaimed_bytes"])
    (local/"remote_archive_cleanup.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__=="__main__":clean(Path(sys.argv[1]),sys.argv[2])
