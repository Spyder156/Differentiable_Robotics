"""Verify every prospective local-approach trajectory and archive a portable native reader."""
import argparse,hashlib,json,shutil,subprocess,zipfile
from pathlib import Path
from analysis import analyze,sha
from viewer import build


def main(h):
    r=h/"continuity_approach";d=analyze(r);build(r)
    ssh=["ssh","-o","BatchMode=yes","-o","ConnectTimeout=12","-i",str(Path.home()/".runpod/ssh/runpodctl-ssh-key"),"-p","28201","root@213.173.110.156"]
    cmd="""python -c 'import hashlib,json;from pathlib import Path;r=Path("/tmp/continuity_approach");d={v["file"]:v["sha256"] for p in (r/"drained").glob("*.json") for v in [json.loads(p.read_text())]};d.update({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (r/"outbox").glob("*.npz")});print(json.dumps(d))'"""
    digests=json.loads(subprocess.check_output(ssh+[cmd],text=True))
    assert len(digests)==d["n"]==55
    for name,dd in digests.items():assert sha(r/"native"/name)==dd
    (r/"remote_integrity.json").write_text(json.dumps(digests,indent=2)+"\n")
    code=r/"code";code.mkdir(exist_ok=True)
    for f in Path(__file__).parent.iterdir():
        if f.is_file() and f.suffix in (".html",".py",".sh"):shutil.copyfile(f,code/f.name)
    for f,alias in [(Path("paper/continuity_grip/live.py"),"frozen_act_live.py"),(Path("paper/continuity_grip/server.py"),"native_server.py"),
                    (Path("paper/continuity_acquisition/native_probe.py"),"native_probe.py"),(Path("paper/continuity_grip/stream.py"),"stream.py")]:shutil.copyfile(f,code/alias)
    paths=sorted(set([r/k for k in ("index.html","protocol.json","reference.json","native_lock.json","results.json","remote_integrity.json")]+
        [p for n in ("code","native","receipts") for p in (r/n).glob("*") if p.is_file()]))
    zz=r/"native-approach-study.zip"
    with zipfile.ZipFile(zz,"w",zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in paths:z.write(p,p.relative_to(r))
    with zipfile.ZipFile(zz) as z:assert z.testzip() is None
    ix=r/"evidence.sha256";ix.write_text("".join(sha(p)+"  "+str(p.relative_to(r))+"\n" for p in paths+[zz]))
    (r/"verified.json").write_text(json.dumps(dict(native=55,paired_starts=11,exact_prewindow_all=sum(c["prewindow_all"] for c in d["checks"]),
               rotated_ticks=sum(c["original_direction_matched_ticks"] for c in d["checks"]),evidence_sha256=sha(ix),bundle_sha256=sha(zz)),indent=2)+"\n")
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("archive",type=Path);main(a.parse_args().archive)
