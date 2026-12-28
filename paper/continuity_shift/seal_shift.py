"""Seal all physical perturbation trials, source references and the independent effect reader."""
import argparse,json,shutil,subprocess,sys,zipfile
from pathlib import Path
from analyze_shift import summary
from report_shift import report
from analyze import loadjson,sha
from finalize import InlineScript


def main(root):
    result=summary(root);report(root);InlineScript().feed((root/"index.html").read_text())
    ssh=["ssh","-o","BatchMode=yes","-o","ConnectTimeout=12","-i",str(Path.home()/".runpod/ssh/runpodctl-ssh-key"),"-p","28201","root@213.173.110.156"]
    cmd="""python -c 'import hashlib,json;from pathlib import Path;r=Path("/tmp/continuity_shift");d={v["file"]:v["sha256"] for p in (r/"drained").glob("*.json") for v in [json.loads(p.read_text())]};d.update({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (r/"outbox").glob("*.npz")});print(json.dumps(d))'"""
    other=json.loads(subprocess.check_output(ssh+[cmd],text=True))
    assert len(other)==result["n"] and all(sha(root/"native"/k)==v for k,v in other.items())
    (root/"remote_integrity.json").write_text(json.dumps(other,indent=2)+"\n")
    prior=root.parent/"continuity_reference";assert sha(prior/"native_lock.json")==loadjson(root/"native_lock.json")[str(Path("/tmp/continuity_reference/native_lock.json"))]
    cb=root/"code";cb.mkdir(exist_ok=True)
    for base in ("continuity_shift","continuity_reference"):
        dest=cb/base;dest.mkdir(exist_ok=True)
        for f in Path(__file__).resolve().parents[1].joinpath(base).iterdir():
            if f.is_file() and f.suffix in (".py",".html",".sh"):shutil.copyfile(f,dest/f.name)
    assets=root/"frozen_reference";assets.mkdir(exist_ok=True)
    for f in [prior/"validation.json",prior/"protocol.json",prior/"native_lock.json",prior/"closure.json"]:shutil.copyfile(f,assets/f.name)
    (assets/"refs").mkdir(exist_ok=True)
    for f in (prior/"refs").glob("*.npz"):shutil.copyfile(f,assets/"refs"/f.name)
    completed=[u for u in result["eligible"].values() if u];audit=result["physical_resets"];changes=[v for v in audit if v["layout"]!="sham"]
    receipt=dict(native=result["n"],source_eligible=len(completed),source_assessed=len(result["eligible"]),physical_layouts=len(audit),sham=len(completed),
                 true_moved=len(changes),moved_feasible=sum(v["feasible"] for v in changes),retained_in_primary=len(changes),
                 identical_resets_all_four=sum(v["physical_start"] for v in result["checks"]),matched_policy_until_first_rgb_fork=sum(v["q_actions_same_to_fork"] for v in result["checks"]),
                 physical_reset_information_disclosed_to_actor=False,original_reference_lock=sha(prior/"native_lock.json"),
                 source_only_calibration=sha(root/"calibration.json"))
    (root/"verified.json").write_text(json.dumps(receipt,indent=2)+"\n")
    paths=[root/n for n in ("index.html","expected.txt","protocol.json","calibration.json","native_lock.json","results.json","verified.json","remote_integrity.json")]
    paths += [p for n in ("code","frozen_reference","native","receipts","reset_audits") for p in (root/n).rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    zname=root/"signed-reference-study.zip"
    with zipfile.ZipFile(zname,"w",zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in sorted(paths):z.write(p,p.relative_to(root))
    with zipfile.ZipFile(zname) as z:assert z.testzip() is None
    ix=root/"evidence.sha256";ix.write_text("".join(sha(p)+"  "+str(p.relative_to(root))+"\n" for p in sorted(paths+[zname])))
    receipt.update(bundle_sha256=sha(zname),evidence_sha256=sha(ix))
    (root/"closure.json").write_text(json.dumps(receipt,indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);main(p.parse_args().root)
