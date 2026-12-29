"""Release only our verified temporary duplicates on the original project pod."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

def main(root):
    folder=root/"transfer";assert (folder/"decision_lock.json").is_file()
    receipt=folder/"spool_released.json"
    if receipt.exists():return
    manifest={}
    for domain in ("act","pi"):
        local={name:folder/domain/name for name in ("gates.pt","gate_audit.json","source_features.npz","source_manifest.json")}
        local.update({"test_features.npz":folder/"pi/test_features.npz","test_decisions.json":folder/domain/"decisions_for_pi.json"})
        for name,path in local.items():manifest[domain+"/"+name]=hashlib.sha256(path.read_bytes()).hexdigest()
    program="""
import hashlib,json,sys
from pathlib import Path
base=Path('/tmp/aktok_recovery_transfer')
rows=json.load(sys.stdin)
files=[]
for name,digest in rows.items():
    p=base/name
    assert p.parent in (base/'act',base/'pi') and p.is_file()
    assert hashlib.sha256(p.read_bytes()).hexdigest()==digest,name
    files.append(p)
n=sum(p.stat().st_size for p in files)
for p in files:p.unlink()
print(n)
"""
    ssh=Path(__file__).resolve().parents[1]/"recovery_integration_model/remote.sh"
    p=subprocess.run(["bash",str(ssh),"python -c "+shlex.quote(program)],input=json.dumps(manifest),text=True,capture_output=True,check=True)
    receipt.write_text(json.dumps(dict(released_bytes=int(p.stdout),matching_hdd_copies=manifest),indent=2)+"\n")
    print(p.stdout.strip(),"bytes released")

if __name__=="__main__":main(Path(sys.argv[1]))
