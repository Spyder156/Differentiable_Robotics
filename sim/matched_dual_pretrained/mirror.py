"""Copy completed native files to the study HDD, comparing compressed bytes to producer hashes."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time


def sha(path):
    with path.open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()


def run(root, once=False):
    worker=root/"pretrained_worker"
    host,port=(worker/"address").read_text().split()
    ssh=["ssh","-i",str(Path.home()/".runpod/ssh/runpodctl-ssh-key"),"-o","BatchMode=yes","-o","ConnectTimeout=12",
         "-o","UserKnownHostsFile="+str(worker/"known_hosts"),"-p",port,"root@"+host]
    dest=root/"pretrained";receipt=dest/"producer_hashes.json"
    copied=json.loads(receipt.read_text()) if receipt.exists() else {}
    while True:
        command="cd /workspace/matched_flow && for f in deployment.json fit.json native_parity.json fixed.pt direct.pt turn.pt extension.json trials/*.npz crossover/*.npz friction/*.npz lookup/*.npz same_process/*.npz paired_clock.json training_schedules.json; do if test -f \"$f\"; then sha256sum \"$f\"; fi; done"
        lines=subprocess.check_output([*ssh,command],text=True).splitlines()
        proposed={}
        for line in lines:
            digest,name=line.split(maxsplit=1)
            assert len(digest)==64 and name.replace("/","").replace("_","").replace(".","").isalnum()
            if copied.get(name)!=digest or not (dest/name).exists():proposed[name]=digest
        if proposed:
            import tarfile
            with subprocess.Popen([*ssh,"cd /workspace/matched_flow && tar -cf - "+" ".join(proposed)],stdout=subprocess.PIPE) as proc:
                with tarfile.open(fileobj=proc.stdout,mode="r|") as src:
                    for member in src:
                        assert member.isfile() and member.name in proposed
                        path=dest/member.name;path.parent.mkdir(exist_ok=True)
                        temp=path.with_suffix(".part")
                        import shutil
                        with temp.open("wb") as writer:shutil.copyfileobj(src.extractfile(member),writer)
                        assert sha(temp)==proposed[member.name]
                        temp.replace(path);copied[member.name]=proposed[member.name]
                if proc.wait()!=0:raise RuntimeError("Transfer failed")
            tmp=receipt.with_suffix(".part");tmp.write_text(json.dumps(copied,indent=2)+"\n");tmp.replace(receipt)
        if once or (dest/"stop_mirror").exists():return
        time.sleep(12)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--once",action="store_true")
    a=p.parse_args();run(a.root,a.once)
