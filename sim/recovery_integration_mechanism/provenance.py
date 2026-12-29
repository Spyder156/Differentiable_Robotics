"""Hash native receipts at production and verify their HDD copy before worker retirement."""
import argparse
import hashlib
import json
import tarfile
from pathlib import Path

GROUPS={
    "mechanism":("results","mechanism/results","*.npz"),
    "alignment_train":("alignment/train","alignment/train","*.npz"),
    "alignment_test":("alignment/test","alignment/test","*.npz"),
    "alignment_attention":("alignment/test","alignment/test","*.npy"),
    "foundation_test":("foundation/results","foundation/results","*.npz"),
    "foundation_source":("foundation_source/results","foundation_source/results","*.npz"),
    "transfer_source":("transfer/source","transfer/source","*.npz"),
    "transfer_test":("transfer/test","transfer/test","*.npz"),
}
EXPECTED={"mechanism":900,"alignment_train":540,"alignment_test":540,"alignment_attention":180,
          "foundation_test":360,"foundation_source":180,"transfer_source":60,"transfer_test":90}

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):h.update(block)
    return h.hexdigest()

def groups(root,n):
    record={}
    for name,paths in GROUPS.items():
        folder=root/paths[n]
        files=sorted(folder.glob(paths[2]));assert len(files)==EXPECTED[name],(name,len(files))
        record[name]={p.name:sha(p) for p in files}
    return record

def make(root,out):
    imports={}
    for k,p in dict(libero="/opt/aktok_recovery_sim/libero.tar.gz",openpi="/opt/aktok_openpi_recovery/release.tar.gz",
               lerobot="/opt/aktok_openpi_recovery/lerobot.tar.gz").items():
        with tarfile.open(p) as tar:
            imports[k]=dict(git=tar.pax_headers.get("comment"),sha256=sha(Path(p)))
    receipt=dict(outputs=groups(root,0),code=imports,
                 official_weights=(Path("/opt/aktok_openpi_recovery/assets_verified").read_text()).splitlines(),
                 tracking_parameters=sha(root/"alignment/fits.npz"))
    out.write_text(json.dumps(receipt,indent=2)+"\n")

def check(root,path):
    r=json.loads(path.read_text())
    assert r["outputs"]==groups(root,1)
    assert r["tracking_parameters"]==sha(root/"alignment/fits.npz")
    assert len(r["official_weights"])==16 and all(s.endswith(": OK") for s in r["official_weights"])
    print("Verified",EXPECTED,"and 16 released weight/asset files")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["make","check"]);p.add_argument("root",type=Path);p.add_argument("path",type=Path)
    a=p.parse_args();globals()[a.stage](a.root,a.path)
