"""Build and audit one portable packet for the camera-to-motor study."""
import argparse
from pathlib import Path
import json
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib
import shutil
import time
from evidence import build
from native_evidence import build as native_evidence


def run(root,source,native,archive):
    display=root/'display';display.mkdir(exist_ok=True)
    if native is not None:
        plan=json.loads((native/'protocol.json').read_text());expected=len(plan['native_panel']);summary=native/'outcomes.json'
        traces=[native/'native'/f't{row["task"]:02d}_i{row["init"]:02d}_{mode}.npz'
                for row in plan['native_panel'] for mode in plan['modes']]
        while True:
            if summary.is_file():
                status=json.loads(summary.read_text())
                if status['n']==expected and all(path.is_file() for path in traces):break
            time.sleep(12)
        native_evidence(native,archive,display)
        shutil.copyfile(native/'protocol.json',display/'native-protocol.json');shutil.copyfile(native/'outcomes.json',display/'native-outcomes.json')
    build(root,source)
    files=['display/index.html','display/architecture.png','display/architecture.pdf','source.json','code/DESIGN.md','code/REPRODUCE.md',
           'results/deployment.json','results/report.json','results/placement_diagnostic.json','results/deployment_scores.npz','results/channels.json',
           'models/lock.json','models/L8/native_lock.json']
    if native is not None:files+=['display/native-rollouts.html','display/native-summary.json','display/native-protocol.json','display/native-outcomes.json']
    path=display/'pixel-clock-evidence.zip';tmp=path.with_suffix('.part')
    with ZipFile(tmp,'w',ZIP_DEFLATED,compresslevel=5) as z:
        for f in files:z.write(root/f,Path(f).name if f.startswith('display/') else f)
    tmp.replace(path)
    with ZipFile(path) as z:
        if z.testzip() is not None:raise ValueError('Portable evidence archive CRC error')
    print(path.stat().st_size,hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--foundation-scale',type=Path);p.add_argument('--native',type=Path)
    p.add_argument('--main-native-archive',type=Path);a=p.parse_args()
    if a.native is not None and a.main_native_archive is None:p.error('Supply the main archive for the registered task instructions')
    run(a.root,a.foundation_scale,a.native,a.main_native_archive)
