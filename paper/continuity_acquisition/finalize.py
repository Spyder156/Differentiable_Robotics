"""Verify all remote native output SHA-256 values and package the auditable browser study."""
import argparse,hashlib,json,shutil,subprocess,zipfile
from pathlib import Path
from report import main as analyze
from viewer import build


def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def main(h):
    r=h/"continuity_acquisition";out=analyze(r);build(h)
    checks=[]
    for local,remote in (("result","continuity_acquisition"),("original_result","continuity_acquisition_original")):
        command="cd /tmp/"+remote+"/result && sha256sum *.npz"
        txt=subprocess.check_output(["ssh","-o","BatchMode=yes","-o","ConnectTimeout=10","-i",str(Path.home()/".runpod/ssh/runpodctl-ssh-key"),"-p","28201","root@213.173.110.156",command],text=True)
        names=set()
        for line in txt.splitlines():
            digest,filename=line.split();assert (r/local/filename).is_file() and sha(r/local/filename)==digest
            checks.append(dict(file=local+"/"+filename,sha256=digest));names.add(filename)
        assert names=={p.name for p in (r/local).glob("*.npz")}
    assert len(checks)==158 and len(out["controlled"])==48
    (r/"remote_integrity.json").write_text(json.dumps(checks,indent=2)+"\n")
    code=r/"code";code.mkdir(exist_ok=True)
    for p in Path(__file__).parent.glob("*"):
        if p.is_file() and p.suffix in (".py",".html",".sh"):shutil.copyfile(p,code/p.name)
    files=sorted(set([r/n for n in ("index.html","protocol.json","original_protocol.json","trials.csv","summary.json","per_trial.json","remote_integrity.json")]+
        list(code.glob("*"))+[p for folder in ("result","original_result","inputs","original_inputs") for p in (r/folder).glob("*.npz")]))
    zipname=r/"acquisition-study.zip"
    with zipfile.ZipFile(zipname,"w",zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p in files:z.write(p,p.relative_to(r))
    with zipfile.ZipFile(zipname) as z:assert z.testzip() is None
    index=r/"evidence.sha256";index.write_text("".join(sha(p)+"  "+str(p.relative_to(r))+"\n" for p in files+[zipname]))
    (r/"verified.json").write_text(json.dumps(dict(native_files=len(checks),pairs=48,common_native_starts=36,integrity_entries=len(files)+1,
             manifest_sha256=sha(index),browser_sha256=sha(r/"index.html")),indent=2)+"\n")


if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("archive",type=Path);main(a.parse_args().archive)
