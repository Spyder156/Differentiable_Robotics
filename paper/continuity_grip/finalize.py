"""Check the 51 native receipts against the original worker and package training/rollout evidence."""
import argparse,hashlib,json,shutil,subprocess,zipfile
from pathlib import Path
from analysis import analyze,sha
from viewer import main as render


def main(h):
    r=h/"continuity_grip"
    d=analyze(r);render(r)
    worker="root@213.173.110.156";ssh=["ssh","-o","BatchMode=yes","-o","ConnectTimeout=12","-i",str(Path.home()/".runpod/ssh/runpodctl-ssh-key"),"-p","28201",worker]
    cmd="""python -c 'import hashlib,json;from pathlib import Path;r=Path("/tmp/continuity_grip");d={v["file"]:v["sha256"] for p in (r/"drained").glob("*.json") for v in [json.loads(p.read_text())]};d.update({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (r/"outbox").glob("*.npz")});print(json.dumps(d))'"""
    receipt=json.loads(subprocess.check_output(ssh+[cmd],text=True))
    for name,digest in receipt.items():assert sha(r/"native"/name)==digest
    assert len(receipt)==len(d["rows"])==51
    checks=json.loads((r/"fit.json").read_text())["runs"]
    for k,v in checks.items():assert sha(r/"heads"/(k+".pt"))==v["sha256"]
    (r/"remote_integrity.json").write_text(json.dumps(receipt,indent=2)+"\n")
    code=r/"code";code.mkdir(exist_ok=True)
    for f in Path(__file__).parent.iterdir():
        if f.is_file() and f.suffix in (".py",".sh"):shutil.copyfile(f,code/f.name)
    for f in Path("sim/continuity_grip").glob("*.py"):shutil.copyfile(f,code/("source_"+f.name))
    shutil.copyfile(Path("paper/continuity_acquisition/native_probe.py"),code/"native_probe.py")
    files=sorted(set([r/n for n in ("index.html","results.json","native_lock.json","protocol.json","fit.json","teacher_echo.json","remote_integrity.json")]+
        [p for n in ("code","heads","native","receipts") for p in (r/n).glob("*") if p.is_file()]))
    zipp=r/"native-gripper-study.zip"
    with zipfile.ZipFile(zipp,"w",zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p in files:z.write(p,p.relative_to(r))
    with zipfile.ZipFile(zipp) as z:assert z.testzip() is None
    idx=r/"evidence.sha256";idx.write_text("".join(sha(p)+"  "+str(p.relative_to(r))+"\n" for p in files+[zipp]))
    (r/"verified.json").write_text(json.dumps(dict(native=51,starts=17,head_sha256={k:v["sha256"] for k,v in checks.items()},strict_comparator_prefixes=d["strict_comparator_prefixes"],evidence_sha256=sha(idx),bundle_sha256=sha(zipp)),indent=2)+"\n")


if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("archive",type=Path);main(a.parse_args().archive)
