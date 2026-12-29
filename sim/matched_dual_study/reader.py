"""Build the shared local reader from audited physical trials."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"matched_dual_pretrained"))
from score import score as flow_score


def film(path,output):
    with np.load(path) as d:
        sheetname=path.stem+".webp"
        if not (output/"frames"/sheetname).exists():
            sheet=Image.new("RGB",(8*128,64*((len(d["frames"])+7)//8)))
            for i,(front,wrist) in enumerate(zip(d["front"],d["wrist"])):
                x=i%8*128;y=i//8*64
                sheet.paste(Image.fromarray(front),(x,y));sheet.paste(Image.fromarray(wrist),(x+64,y))
            sheet.save(output/"frames"/sheetname,quality=86)
        return dict(times=d["frames"].tolist(),launch=d["launch"].tolist(),steps=int(d["steps"]),
                    score=d["scores"].tolist(),goal=int(d["success"]),image="frames/"+sheetname)


def main(root):
    out=root/"reader";(out/"frames").mkdir(parents=True,exist_ok=True)
    small=root.parent/"matched_dual_native"
    native=json.loads((small/"native_results.json").read_text())
    for src,name in ((small/"stories","stories"),(small/"displacement/replay.html","displacement.html"),(small/"architecture.png","architecture.png"),(small/"architecture.pdf","architecture.pdf"),(small/"viewer","scratch"),(root.parent/"matched_dual_actor/replay.html","demonstration.html")):
        target=out/name
        if not target.exists() and src.exists():target.symlink_to(src,target_is_directory=src.is_dir())
    score=flow_score(root/"pretrained")
    visual=[]
    by_case={r["case"]:r for r in score["rows"]}
    for case in score["fully_paired"]:
        visual.append(dict(id=case,instruction=by_case[case]["instruction"],modes={
                m:film(root/"pretrained/trials"/(case+"_"+m+".npz"),out) for m in ("stock","fixed","direct","turn")}))
    scratch=[]
    for prefix,label in (("","1,800 updates"),("mature_","18,000 updates")):
        names=[prefix+m+"_11" for m in ("fixed","direct","turn")]
        if not all(m in native["goals"] for m in names):continue
        # Only count whole starts for which all compared treatments physically finished.
        rosters=[{p.stem:p for p in (small/"trials"/tag).glob("*_i12.npz")} for tag in names]
        keys=sorted(set.intersection(*(set(r) for r in rosters)))
        groups={}
        for group in ("all","short","long"):
            cases=[c for c in keys if group=="all" or (c.startswith("10_")== (group=="long"))]
            goals=[]
            for roster in rosters:
                total=0
                for c in cases:
                    with np.load(roster[c]) as d:total+=int(d["success"] if "success" in d else d["goal"])
                goals.append(total)
            groups[group]=dict(n=len(cases),goals=goals)
        scratch.append(dict(label=label,groups=groups))
    credit_path=root/"credit/headline.json"
    credit=json.loads(credit_path.read_text()) if credit_path.exists() else {}
    credit_reader=root/"credit/reader/index.html"
    if credit_reader.exists() and not (out/"credit").exists():(out/"credit").symlink_to(credit_reader.parent,target_is_directory=True)
    displacement=small/"displacement/native_scores.json"
    stress=json.loads(displacement.read_text())["modes"] if displacement.exists() else {}
    constant_files=sorted((small/"trials/constant6_11").glob("*_i12.npz"))
    cadence={}
    if len(constant_files)==8:
        for tag in ("fixed_11","constant6_11","reward_fixed_direct_11","reward_fixed_turn_11"):
            solved=0
            for case in constant_files:
                with np.load(small/"trials"/tag/case.name) as trial:
                    solved+=int(trial["goal"] if "goal" in trial else trial["success"])
            cadence[tag]=solved
    receipt=dict(cadence=cadence,displacement=stress,scratch=scratch,pi=score["panels"],visual=visual,controls=score["audited_actions"],files=score["total_native_files"],
                 extra=score["additional"],credit=credit,credit_reader=credit_reader.exists(),
                 rerun=(out/"rollouts/matched.rrd").is_file())
    (out/"study.js").write_text("window.STUDY="+json.dumps(receipt,separators=(",",":"))+";\n")
    shutil.copyfile(HERE/"reader.html",out/"index.html")
    report=HERE.parent.parent/"artifacts/matched_dual"
    for name in ("RESULTS.md","OUTCOMES.json"):
        if (report/name).is_file():
            shutil.copyfile(report/name,out/name)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);main(p.parse_args().root)
