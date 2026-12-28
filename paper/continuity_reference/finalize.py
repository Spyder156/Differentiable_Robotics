"""Audit original receipts, seal source assets, and package the portable few-shot experiment."""
import argparse,json,shutil,subprocess,zipfile
from pathlib import Path
from html.parser import HTMLParser
from analyze import summarize,sha
from viewer import report

class InlineScript(HTMLParser):
    active=False
    def handle_starttag(self,t,attrs):
        if t=="script":self.active=True
    def handle_endtag(self,t):
        if t=="script":self.active=False
    def handle_data(self,data):
        if self.active:subprocess.run(["node","--check"],input=data,text=True,check=True)

def main(root):
    result=summarize(root)
    report(root)
    InlineScript().feed((root/"index.html").read_text())
    ssh=["ssh","-o","BatchMode=yes","-o","ConnectTimeout=12","-i",str(Path.home()/".runpod/ssh/runpodctl-ssh-key"),"-p","28201","root@213.173.110.156"]
    cmd="""python -c 'import hashlib,json;from pathlib import Path;r=Path("/tmp/continuity_reference");d={v["file"]:v["sha256"] for p in (r/"drained").glob("*.json") for v in [json.loads(p.read_text())]};d.update({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (r/"outbox").glob("*.npz")});print(json.dumps(d))'"""
    hashes=json.loads(subprocess.check_output(ssh+[cmd],text=True))
    assert len(hashes)==result["n"]==72 and all(sha(root/"native"/name)==h for name,h in hashes.items())
    (root/"remote_integrity.json").write_text(json.dumps(hashes,indent=2)+"\n")
    receipt=dict(native=72,physical_starts=18,instructions=9,separate_calibration_starts=18,actor_seeds=[11],native_gate="fresh episode every arm",
                 initial_resets_exact=sum(c["physical_start"] for c in result["checks"]),first_camera_only_change=sum(c["first_change_only_xyz"] for c in result["checks"]),
                 all_forward_commands_reconstructed=True,source_object_annotations="target silhouette in demonstration first frame; held grasp and lift timing",
                 new_scene_input="RGB plus measured robot state; no ground-truth depth, object pose, goal clauses, target mask or simulator interventions")
    (root/"verified.json").write_text(json.dumps(receipt,indent=2)+"\n")
    code=root/"code";code.mkdir(exist_ok=True)
    for f in Path(__file__).parent.iterdir():
        if f.is_file() and f.suffix in (".py",".sh",".html"):shutil.copyfile(f,code/f.name)
    repo=Path(__file__).resolve().parents[2]
    for sub,file in [("paper/continuity_pose","calibrate.py"),("paper/continuity_pose","pose_math.py"),("paper/continuity_grip","live.py"),
                    ("paper/continuity_grip","server.py"),("paper/continuity_grip","stream.py"),("paper/continuity_acquisition","native_probe.py"),("sim","sim_server.py")]:
        dst=code/"upstream"/sub/file;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(repo/sub/file,dst)
    locks=json.loads((root/"native_lock.json").read_text())
    for dirname in ("refs","code"):
        for f in (root/dirname).glob("*"):
            r="/tmp/continuity_reference/"+str(f.relative_to(root))
            if r in locks:assert sha(f)==locks[r]
    resources=("index.html","protocol.json","validation.json","native_lock.json","results.json","remote_integrity.json","verified.json")
    files=[root/k for k in resources]+[p for n in ("refs","val","native","receipts","code") for p in (root/n).rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    pack=root/"reference-study.zip"
    with zipfile.ZipFile(pack,"w",zipfile.ZIP_DEFLATED,compresslevel=3) as out:
        for p in sorted(files):out.write(p,p.relative_to(root))
    with zipfile.ZipFile(pack) as check:assert check.testzip() is None
    index=root/"evidence.sha256";index.write_text("".join(sha(p)+"  "+str(p.relative_to(root))+"\n" for p in sorted(files+[pack])))
    receipt.update(evidence_sha256=sha(index),bundle_sha256=sha(pack))
    (root/"closure.json").write_text(json.dumps(receipt,indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);main(p.parse_args().root)
