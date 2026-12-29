"""Build portable, synchronized exterior/wrist replays from the recorded native frames."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

META={
    "mechanism":dict(title="What makes a retry work?", intro="Starting from the same recorded control history, the simulator executes five alternatives. The four feedback controllers cross two choices: continue or restart the reference phase, and use or omit a one-time visual position correction. Each receives the measured hand pose.", cases="rows",arms="arms", src="results",
        names={"carry":"Replay the queued commands","forward_pose":"Track forward with pose","forward_image_pose":"Track forward with vision and pose","rewind_pose":"Restart with pose","rewind_image_pose":"Restart with vision and pose"}),
    "alignment":dict(title="Can the action identify what to align?", intro="Every robot uses the same reference grasp, camera calibration and remaining source trajectory. The annotated reference has a source object mask. The other vision methods use the source photo, current photo and planned hand position to estimate how the remaining three-dimensional action path should shift horizontally. Learned models saw six source instructions. All methods receive one source demonstration for each evaluated instruction.", cases="test",arms="arms",src="test",
        names={"zero":"Pose tracking, zero shift","gaussian":"Untrained visual matching","imitation":"Learned from teacher shifts","return_weighted":"Learned from successful shifts","annotated":"Masked reference teacher"}),
    "self_tracking":dict(title="Can ACT track its own predicted path?", intro="One unmodified ACT proposes the same kind of twenty-command sequence every ten ticks. The three executors either use the action sequence directly or correct its translation toward the actor’s own ordered prediction. The blind control estimates motion once at plan launch. The live controller measures the actual hand displacement between launches.", cases="rows",arms="methods",src="rollouts",
        names={"base":"Queued ACT","predicted_feedback":"Predicted within-chunk feedback","live_feedback":"Measured within-chunk feedback"}),
    "foundation":dict(title="Released π0.5 with the same recovery maneuver",intro="The public π0.5-LIBERO checkpoint observes the exterior and wrist cameras. The five-command arm uses the released example’s cadence. The ten-command arms give the policy and the compact ACT the same regular query budget. Switching on the supplied recovery gives both actors access to the same visually aligned source maneuver.",cases="cases",arms="arms",src="results",
        names={"carry10":"π0.5, ten commands","early_retry10":"π0.5 with early recovery","late_retry10":"π0.5 with late recovery","carry5":"π0.5, five commands"})
}

def build(root, dest, family):
    cfg=META[family]
    spec=json.loads((root/"protocol.json").read_text())
    summary=json.loads((root/"summary.json").read_text())
    dest.mkdir(parents=True,exist_ok=True)
    (dest/"frames").mkdir(exist_ok=True)
    cases=[]
    for r in spec[cfg["cases"]]:
        key=r["id"]
        obj=dict(id=key,task=r["task_name"],mode=r["mode"],layout=r["init"],cohort=r.get("cohort",""),arms={})
        for arm in spec[cfg["arms"]]:
            with np.load(root/cfg["src"]/(key+"_"+arm+".npz")) as f:
                if "instruction" in f:obj["instruction"]=str(f["instruction"])
                frames=(f["ticks"] if family in ("mechanism","alignment") else f["frames"]).tolist()
                tile=64;cols=8; count=len(frames)
                fname=key+"_"+arm+".webp"
                target=dest/"frames"/fname
                if not target.exists():
                    sheet=Image.new("RGB",(tile*cols,tile*2*((count+cols-1)//cols)))
                    for i,(ex,wr) in enumerate(zip(f["rgb"],f["wrist"])):
                        x=(i%cols)*tile;y=(i//cols)*tile*2
                        sheet.paste(Image.fromarray(ex).resize((tile,tile)),(x,y))
                        sheet.paste(Image.fromarray(wr).resize((tile,tile)),(x,y+tile))
                    temp=target.with_suffix(".partial");sheet.save(temp,format="WEBP",lossless=True,method=1);temp.replace(target)
                data=dict(frames=frames,image="frames/"+fname,success=bool(f["success"]),terminal=frames[-1])
                if family in ("mechanism","alignment"):data["decision"]=int(f["decision"])
                if family=="foundation":data.update(decision=int(f["fork"]),launch=f["launch"].tolist())
                if family=="self_tracking":
                    data.update(launch=f["launch"].tolist(),err=(np.linalg.norm(f["error"],axis=1)*1000).round(1).tolist(),
                                correction=np.linalg.norm(f["a"][:,:3]-f["nominal"][:,:3],axis=1).round(3).tolist())
                obj["arms"][arm]=data
        cases.append(obj)
    data=dict(title=cfg["title"],intro=cfg["intro"],names=cfg["names"],family=family,cases=cases,panels=summary["panels"])
    (dest/"data.js").write_text("window.STUDY="+json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("</","<\\/")+";\n")
    shutil.copyfile(Path(__file__).with_name("replays.html"),dest/"index.html")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("family",choices=META)
    p.add_argument("root",type=Path)
    p.add_argument("dest",type=Path)
    a=p.parse_args();build(a.root,a.dest,a.family)
