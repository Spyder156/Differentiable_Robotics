"""Build and verify a self-contained offline copy of the figure and data reader."""
import argparse,hashlib,json,shutil,tempfile,zipfile
from pathlib import Path
from verify_page import inspect as inspect_browser

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        while b:=f.read(1<<20):h.update(b)
    return h.hexdigest()
def build(root):
    paths=[root/k for k in ("index.html","analysis.json","architecture.svg","architecture.pdf","architecture.png","reader_preview.png","archive_verification.json")]
    paths.extend(sorted((root/"images").glob("*.webp")))
    for f in ("source_lock.json","servo/protocol.json","servo/replication_protocol.json","material/protocol.json","causality.json","verification.json","pixel_parity.json","product/protocol.json","world/protocol.json","material/confirmation/protocol.json","raw_control_aligned/source_lock.json","recorded_clock/protocol.json","evidence_audit/acquisition.json"):
        paths.append(root/"results"/f)
    dest=root/"inertia-camera-study.zip";used={p.relative_to(root).as_posix():sha(p) for p in paths}
    tmp=dest.with_suffix(".part")
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in paths:z.write(p,"inertia-camera-study/"+p.relative_to(root).as_posix())
        z.writestr("inertia-camera-study/manifest.json",json.dumps(used,indent=1))
    tmp.replace(dest)
    with tempfile.TemporaryDirectory(dir=root) as td:
        with zipfile.ZipFile(dest) as z:z.extractall(td)
        folder=Path(td)/"inertia-camera-study"
        for k,v in used.items():assert sha(folder/k)==v
        inspect_browser(folder)
    (root/"package_verification.json").write_text(json.dumps(dict(sha256=sha(dest),bytes=dest.stat().st_size,files=len(used)+1,clean_extraction=True,selectors_and_links_verified=True),indent=1));print(dest)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);a=p.parse_args();build(a.root)
