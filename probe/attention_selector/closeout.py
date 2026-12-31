"""Create a compact verified offline reader with the actual physical scores and all decision locks."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
import zipfile
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from protocol import OUT,BASE,sha,save
from data import read
from reader import make
from browser_check import check


def figure(root):
    panel=read(root/"test/secondary_results.json")["cohorts"]["strict"]
    methods=["return/schedule","return/robot_plan","return/latest","return/turn","time/common_turn","imitation/turn"]
    names=["Time","Robot and plan","Latest state","Relative-slot turn","Shared-position turn","Imitation-credit turn"]
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.2),layout="constrained",sharey=True)
    for ax,opt,title in zip(axes,("extra_pass","refresh"),("Cached second attention pass","Fresh foundation query")):
        data=panel["options"][opt];normal=data["goals"][0]
        for i,m in enumerate(methods):
            if m not in data["policies"]:continue
            row=data["policies"][m];c=row["against_carry"];point=100*c["change"];lo,hi=100*np.array(c["interval"])
            ax.plot([lo,hi],[i,i],color="#326c70",lw=2)
            ax.scatter([point],[i],s=35,color="#955634" if m=="time/common_turn" else "#22575d",zorder=3)
        ax.axvline(0,color="#6c7774",linestyle="--",linewidth=.8)
        ax.set_title(title);ax.set_xlabel("Change in whole-task success (pp)")
        ax.spines[["top","right"]].set_visible(False);ax.grid(axis="x",alpha=.16)
    axes[0].set_yticks(range(len(names)),names);axes[0].invert_yaxis()
    fig.suptitle(f'One extra intervention on half of {panel["n"]} exact forks · task-cluster 95% intervals')
    for ext in ("png","pdf"):fig.savefig(root/("native-budget."+ext),dpi=180)
    plt.close(fig)


def build(root,stage):
    make(root);figure(root)
    if stage=="complete":make(root,"disturbed")
    evidence=BASE/"attention_credit"
    merged=root/"e2e";merged.mkdir(exist_ok=True)
    for name in ("protocol.json","training.json","held_lock.json","history_protocol.json","history_lock.json","results.json","history_results.json"):
        if (evidence/name).is_file():shutil.copy2(evidence/name,merged/name)
    page=root/"index.html";text=page.read_text();extra='<h2>Research figures and end-to-end credit</h2><p><a href="native-budget.pdf">Paired native goal differences and task uncertainty</a>'
    if (merged/"results.json").is_file():extra+=' · <a href="e2e/results.json">Terminal-trained mixer outcomes</a>'
    if (merged/"history_results.json").is_file():extra+=' · <a href="e2e/history_results.json">Unchanged-weight camera-history ablation</a>'
    if (root/"live_physical.json").is_file():extra+=' · <a href="live_physical.json">Audited repeated native budgets</a>'
    extra+='</p>';page.write_text(text.replace('<h2>Exposure and interpretation</h2>',extra+'<h2>Exposure and interpretation</h2>'))
    relevant=["index.html","time_geometry.html","slot-geometry.png","slot-geometry.pdf","native-budget.png","native-budget.pdf",
              "protocol.json","secondary_protocol.json","donor_protocol.json","results.json","models/weights_lock.json",
              "imitation/complete.json","imitation/models/model_lock.json","time_models/model_lock.json","e2e"]
    if stage=="complete":relevant+=["disturbed.html","disturbed/protocol.json","disturbed/roster.json","disturbed/secondary_results.json","disturbed/donor_results.json"]
    for split in (("test","disturbed") if stage=="complete" else ("test",)):
        relevant.extend(split+"/"+n for n in ("decisions.json","decision_lock.json","time_decisions.json","imitation_decisions.json","all_choices_lock.json","secondary_results.json","donor_results.json","rewards.json","time_verified.json"))
    for live in ("live_physical.json","rolling_physical.json","learned_physical.json"):
        if (root/live).exists():relevant.append(live)
    files=set()
    for n in relevant:
        p=root/n
        if p.is_dir():files.update(x for x in p.rglob("*") if x.is_file())
        else:files.add(p)
    archive=root/f"attention-selector-{stage}.zip";temp=archive.with_suffix(".part")
    with zipfile.ZipFile(temp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(files):z.write(p,str(p.relative_to(root)))
    with zipfile.ZipFile(temp) as z:
        assert z.testzip() is None
        for p in files:assert hashlib.sha256(z.read(str(p.relative_to(root)))).hexdigest()==sha(p)
        with tempfile.TemporaryDirectory(dir=root/"qa") as tmp:
            extracted=Path(tmp);z.extractall(extracted);browser=check(extracted,True)
    temp.replace(archive)
    save(root/(stage+"_archive_verified.json"),dict(archive=archive.name,sha256=sha(archive),bytes=archive.stat().st_size,members=len(files),browser=browser))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("primary","complete"));a=p.parse_args();build(OUT,a.stage)
