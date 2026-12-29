"""Build the complete fixed-curvature and conditional-readout comparison."""
import json
import shutil
import sys
from pathlib import Path

def main(root):
    base=root/"curvature";dest=root/"reader/curvature";dest.mkdir(parents=True,exist_ok=True)
    data={}
    for name in ("reference","option"):
        p=base/(name+"_summary.json")
        if p.exists():data.update(json.loads(p.read_text()))
    labels={"act_to_act":"Compact ACT → compact ACT · reference retry","act_to_pi":"Compact ACT → released π0.5 · reference retry",
            "pi_to_act":"Released π0.5 → compact ACT · reference retry","pi_to_pi":"Released π0.5 → released π0.5 · reference retry",
            "option_to_option":"Compact ACT → compact ACT · learned recovery intention"}
    payload={k:dict(label=labels[k],**v) for k,v in data.items()}
    (dest/"data.js").write_text("window.CURVES="+json.dumps(payload,separators=(",",":"))+";\n")
    shutil.copyfile(Path(__file__).with_name("view.html"),dest/"index.html")

if __name__=="__main__":main(Path(sys.argv[1]))
