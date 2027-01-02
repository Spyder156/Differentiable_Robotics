"""Publish same-family learning curves from complete matched native evaluation panels."""
import argparse
import csv
import json
from html import escape
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def pi_rows(root):
    base = root/"full_pi_pilot"
    roster = {c["id"] for c in read(base/"native/registration.json")["cases"]}
    rows = []
    for mode,label in (("stock","Conventional"),("turn","Motion-based chunks"),("fixed","Mixer with regular chunks")):
        for folder in sorted((base/"native/evidence"/mode).glob("step*")):
            files={p.stem:p for p in folder.glob("*.npz")}
            receipt=base/"outputs"/mode/folder.name/"receipt.json"
            if set(files)!=roster or not receipt.is_file():
                continue
            model=read(receipt)
            assert model["full_random"] and not model["any_pretrained_weights"]
            goals=0
            for case, path in files.items():
                with np.load(path,allow_pickle=False) as tape:
                    assert str(tape["case"])==case
                    goals+=int(tape["goal"])
            rows.append(dict(family="Full-size π0.5",method=label,seed=model["seed"],updates=model["step"],
                             train_seconds=model["train_gpu_seconds"],solved=goals,runs=len(roster)))
    return rows


def act_rows(root):
    report=read(root/"stock_act_pair/results.json")
    rows=[]
    for key,values in report["complete_cohorts"].items():
        parts=key.split("_")
        if len(parts)!=4:continue
        mode,seed,step,schedule=parts
        label={("stock","fixed"):"Conventional",("mixed","fixed"):"Mixer with regular chunks",
               ("turn","turn"):"Motion-based chunks"}.get((mode,schedule))
        if label is None or values["denominator"]!=16:continue
        rows.append(dict(family="ACT",method=label,seed=int(seed),updates=int(step),train_seconds=values["gpu_seconds"],
                         solved=values["solved"],runs=values["denominator"]))
    return rows


def draw(dest,rows):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    style={"Conventional":("#273b4e","o"),"Mixer with regular chunks":("#ae722d","s"),
           "Motion-based chunks":("#007763","x")}
    fig,axes=plt.subplots(2,2,figsize=(10.8,7.5),sharey=True,layout="constrained")
    for i,family in enumerate(("ACT","Full-size π0.5")):
        for j,(axis_key,axis_label) in enumerate((("updates","Optimizer updates"),("train_seconds","Training-only GPU minutes"))):
            ax=axes[i,j]
            for label,(color,mark) in style.items():
                group=sorted((r for r in rows if r["family"]==family and r["method"]==label and r["seed"]==11),
                             key=lambda r:r[axis_key])
                if group:
                    x=[r[axis_key]/(60 if j else 1) for r in group]
                    ax.plot(x,[r["solved"] for r in group],color=color,marker=mark,fillstyle="none",label=label,lw=1.6)
            ax.set_title(family,loc="left",fontsize=12);ax.set_xlabel(axis_label)
            ax.set_ylim(-.6,16.6);ax.set_yticks([0,4,8,12,16]);ax.grid(alpha=.2)
            ax.spines[["top","right"]].set_visible(False)
            if j==0:ax.set_ylabel("Tasks solved on 16 starts")
            if ax.lines:ax.legend(loc="upper left",fontsize=8,frameon=False)
    fig.suptitle("Learning from random weights on the same demonstrations · seed 11",fontsize=15)
    for ext in ("png","pdf"):
        fig.savefig(dest/f"learning-curves.{ext}",dpi=175)
    plt.close(fig)


def main(root):
    dest=root/"equal_backends";dest.mkdir(exist_ok=True)
    rows=sorted(pi_rows(root)+act_rows(root),key=lambda r:(r["family"],r["seed"],r["updates"],r["method"]))
    if not rows:return
    draw(dest,rows)
    with (dest/"results.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    h=["""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Equal-training backend comparison</title><style>body{margin:35px auto;max-width:960px;background:#faf9f4;color:#1c2c26;font:17px/1.5 system-ui;padding:0 18px}h1,h2{font-family:Georgia,serif;line-height:1.12}h1{font-size:clamp(36px,5vw,56px)}a{color:#146148}img{width:100%}td,th{text-align:left;border-bottom:1px solid #c5cbc4;padding:6px 12px 6px 0}table{border-collapse:collapse;font-variant-numeric:tabular-nums}.scroll{overflow:auto}</style><main>
<h1>Does the robot solve more tasks when it learns its action chunks?</h1><p>We train the conventional and modified controllers from random weights, then let each act in LIBERO from the same starting scenes. Both families use the same 300 training demonstrations and hold out 54 for validation. Each comparison uses a common physical roster of 16 starts and the simulator’s official task-completion signal.</p>
<p>For ACT the standard controller is LeRobot’s conditional variational autoencoder with a randomly initialized ResNet. For π0.5 it is the full-size upstream LIBERO architecture. The modification adds causal mixing of camera and robot observations and uses bends in the resulting representation to decide when the ordered action sequence should be replaced.</p>
<figure><a href="learning-curves.pdf"><img src="learning-curves.png" alt="Held LIBERO tasks solved versus training updates and GPU minutes within each policy family"></a><figcaption>Each point is a completed cohort. Shared endpoints can overlap. Only training compute goes on the right-hand axis. Initialization, compilation and evaluation take additional time. The table includes every measured seed.</figcaption></figure>
<p><a href="results.csv">Numerical results</a> · <a href="source/registration.json">Training split</a> · <a href="historical.pdf">Earlier miniature experiments</a></p>
<h2>Measured checkpoints</h2><div class="scroll"><table><tr><th>Architecture</th><th>Backend</th><th>Seed</th><th>Updates</th><th>Train minutes</th><th>Tasks solved</th></tr>"""]
    for r in rows:
        h.append("<tr>"+"".join(f"<td>{escape(str(s))}</td>" for s in (
            r["family"],r["method"],r["seed"],f'{r["updates"]:,}',f'{r["train_seconds"]/60:.2f}',f'{r["solved"]}/{r["runs"]}'))+"</tr>")
    h.append("</table></div></main></html>")
    (dest/"index.html").write_text("\n".join(h))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("data_root",type=Path);main(parser.parse_args().data_root)
