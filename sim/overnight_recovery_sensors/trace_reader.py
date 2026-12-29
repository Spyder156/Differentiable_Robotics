"""Make a portable native film and full-space bend inspector from sealed decisions."""
import json
from pathlib import Path
import sys

import numpy as np

from report import strip
from score import read,save,sha


def main(base):
    p=base/"sensor_readout/third";n=base/"recovery_third"
    d=read(p/"decisions.json");tr=read(p/"trace.json");rows={r["id"]:r for r in d["rows"]}
    assert tr["ids"]==list(rows)
    source={}
    for i,key in enumerate(tr["ids"]):
        with np.load(n/"exposed"/(key+".npz"))as z:
            source[key]=dict(instruction=str(z["instruction"]),ticks=z["ticks"].tolist(),
                             q=(z["q"][:,-2:]*1000).tolist(),exterior=strip(z["rgb"]),wrist=strip(z["wrist"]))
        for k,a in tr["surfaces"].items():
            assert abs(a["score"][i][-1]-rows[key]["per_seed"]["angle_"+k][0])<2e-6
        source[key]["decisions"]={k:v for k,v in rows[key]["choices"].items()if k.startswith("angle")}
    tr.update(observations=source)
    out=p/"reader";out.mkdir(exist_ok=True)
    html=Path(__file__).with_name("trace.html").read_text().replace("__DATA__",json.dumps(tr,separators=(",",":")).replace("</","<\\/"))
    (out/"index.html").write_text(html)
    save(p/"trace_receipt.json",dict(source_camera_clips=90,rows=45,coordinates=4610,
                  camera_seed=11,decisions_sha256=sha(p/"decisions.json"),trace=sha(p/"trace.json"),web=sha(out/"index.html"),
                  projected_source_variance=sum(tr["source_variance_explained"]),final_score_tolerance=2e-6,
                  source=sha(Path(__file__).with_name("trace.py"))))


if __name__=="__main__":main(Path(sys.argv[1]))
