"""An offline camera reader for the full-pose physical diagnostic and its source controls."""
import argparse,base64,io,json
from pathlib import Path
from html import escape
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation as Rot
from pose_math import template_world

NAMES={"parent":"Original ACT","position":"Source positions + gripper","pose":"Source positions + orientations + gripper","angular_sham":"Rotated angular-command sham"}
def table(h,rows):
    return "<table><thead><tr>"+"".join("<th>"+escape(v)+"</th>" for v in h)+"</tr></thead><tbody>"+"".join("<tr>"+"".join("<td>"+escape(str(x))+"</td>" for x in r)+"</tr>" for r in rows)+"</tbody></table>"

def imgs(rgb):
    out=[]
    for v in rgb:
        b=io.BytesIO();Image.fromarray(v).save(b,format="JPEG",quality=73);out.append(base64.b64encode(b.getvalue()).decode())
    return out

def build(root):
    data=json.loads((root/"results.json").read_text());p=json.loads((root/"protocol.json").read_text());src=json.loads((root/"calibration.json").read_text())
    groups={"familiar":"5 familiar","all_heldout":"6 held-out"}
    def fmt(v):return "—" if v is None else f"{v:.1f}"
    tally=table(["Task group","Control","Target touch","Target grasp","Held lift","Placement","Complete goal","Median position error at grasp waypoint","Median angle error at grasp waypoint"],[
       [g,NAMES[m],*[data["total"][k+"/"+m][z] for z in ("contact","grasp","lift","place","goal")],fmt(data["total"][k+"/"+m]["median_position_error_mm"])+" mm",fmt(data["total"][k+"/"+m]["median_orientation_error_deg"])+"°"] for k,g in groups.items() for m in NAMES])
    pairs=table(["Cohort","Matched comparison","Grasp gains / losses","Lift gains / losses","Task gains / losses"],[
      [g,NAMES[a]+" vs "+NAMES[b],*[" / ".join(str(x) for x in data["effects"][k+"/"+a+"_vs_"+b][z]) for z in ("grasp","lift","goal")]]
      for k,g in groups.items() for a,b in (("position","parent"),("pose","position"),("pose","parent"),("pose","angular_sham"))])
    pos=table(["Source object","Example","Source grasp and held lift","Maximum replayed state error","Maximum replayed command error"],[
       [v["target"],v["source"],"yes" if v["grasp"] and v["lift"] else "no",v["max_state_abs"],v["max_command_abs"]] for v in src["objects"]])
    buf={}
    for rr in data["records"]:
        key=rr["case"];m=rr["mode"];on=rr["onset"];end=on+rr["span"]
        with np.load(root/"templates"/(rr["target"]+".npz")) as f:ref={k:f[k] for k in f.files}
        with np.load(root/"native"/(key+"_"+m+".npz")) as archive:
            f={k:archive[k] for k in ("q","terminals","frames","wrist_rotation","object_pose","applied","finger","grasp","rise","instruction","rgb")}
            T=len(f["q"]);sub=int(f["terminals"][0]);tt=f["frames"].tolist();tidx=np.minimum(tt,T-1);errors=[];ach=[];planned=[];color=[]
            for camera_tick,tick in zip(tt,tidx):
                t=int(tick);s=Rot.from_rotvec(f["wrist_rotation"][t]);ach.append(s.as_matrix().round(4).tolist())
                if on<=t<end:
                    wp,wt=template_world(f["object_pose"][on],ref,max(0,t-on-24))
                    errors.append([round(1000*float(np.linalg.norm(wp-f["q"][t,:3])),1),round(float(np.rad2deg((wt*s.inv()).magnitude())),1)])
                    planned.append(wt.as_matrix().round(4).tolist())
                else:errors.append(None);planned.append(None)
                meas=min(camera_tick,len(f["grasp"])-1)
                color.append([bool(f["applied"][t,6]>.5),bool(f["finger"][meas,sub].any()),bool(f["grasp"][meas,sub]),bool(f["grasp"][meas,sub] and f["rise"][meas,sub]>=.025)])
            buf.setdefault(key,{})[m]=dict(n=T,name=str(f["instruction"]),target=rr["target"],on=on,end=end,t=tt,img=imgs(f["rgb"]),
                            error=errors,actual=ach,desired=planned,status=color,goal=rr["goal"],grasp=rr["grasp"],lift=rr["lift"])
    st=data["total"];s=st["all_heldout/pose"];x=st["all_heldout/position"];a=st["all_heldout/parent"];u=st["all_heldout/angular_sham"]
    intro=f"The full source pose produced {s['grasp']}/6 held-out target grasps, {s['lift']} held lifts, {s['place']} placements and {s['goal']} completed instructions. Replaying positions and the same gripper sequence while leaving wrist rotation to ACT produced {x['grasp']} grasps and {x['lift']} lifts. The original ACT produced {a['grasp']} grasps, and the angular sham produced {u['grasp']}."
    audit=f"All {sum(c['all_prewindow_prefixes'] for c in data['checks'])}/11 starts had identical physical prefixes across four arms. In {sum(c['initial_difference_only_orientation'] for c in data['checks'])}/11 position vs full-pose pairs, any first command difference was confined to the three rotation coordinates. The directional sham matched {sum(c['matched_angular_directions'] for c in data['checks'])} actual full-pose commands’ angular magnitude and vertical component, with {sum(c['extended_sham_tail'] for c in data['checks'])} additional tail controls beyond its paired source trace."
    maxrot=max(v["max_eef_obs_vs_controlled_site_rad"] for v in src["objects"])
    body=Path(__file__).with_name("viewer.html").read_text()
    for k,v in {"INTRO":intro,"TOTALS":tally,"PAIRED":pairs,"POS":pos,"AUDIT":audit,"SITE":f"{np.rad2deg(maxrot):.1f}°","NAMES":json.dumps(NAMES),"DATA":json.dumps(buf,separators=(",",":"))}.items():body=body.replace("@@"+k+"@@",v)
    (root/"index.html").write_text(body)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("root",type=Path);build(a.parse_args().root)
