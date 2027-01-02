"""Collect measured whole-task learning curves from paired experiments on LIBERO."""
import argparse
import csv
import json
from pathlib import Path


def json_at(path):
    return json.loads(path.read_text())


def historical(root):
    source = json_at(root/"fair_motion/pi_mini/learning_curve.json")["panels"]
    labels = {"stock":"Conventional OpenPI", "mixed_fixed":"Mixer with regular chunks", "turn":"Mixer with motion-based chunks"}
    rows = []
    for panel, record in source.items():
        assert record["n"] == record["expected"] == len(record["starts"])
        for step, scores in record["rows"].items():
            for key, label in labels.items():
                rows.append(("Earlier 17.13M OpenPI",panel,label,int(step),scores[key]["goals"],record["n"]))
    source = json_at(root/"matched_dual_actor/native_training_gain.json")["outcomes"]["all40"]
    for step,prefix in ((1800,""),(18000,"mature_")):
        for key,label in (("fixed","Mixer with regular chunks"),("turn","Mixer with motion-based chunks")):
            rows.append(("Earlier ACT-style motor","shared frozen encoder",label,step,source["goals"][prefix+key],source["n"]))
    return rows


def build(root):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    rows=historical(root)
    dest=root/"equal_backends"
    dest.mkdir(exist_ok=True)
    with (dest/"historical.csv").open("w",newline="") as file:
        writer=csv.writer(file)
        writer.writerow(["experiment","panel","method","updates","official_successes","rollouts"])
        writer.writerows(rows)
    panels=[("Earlier 17.13M OpenPI","full","OpenPI miniature · 240 rollouts"),
            ("Earlier ACT-style motor","shared frozen encoder","ACT-style motor · 40 rollouts")]
    colors={"Conventional OpenPI":"#273b4e","Mixer with regular chunks":"#b87730","Mixer with motion-based chunks":"#007763"}
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.6),sharey=True,layout="constrained")
    for ax,(experiment,panel,title) in zip(axes,panels):
        subset=[r for r in rows if r[:2]==(experiment,panel)]
        for method,color in colors.items():
            one=sorted((r for r in subset if r[2]==method),key=lambda r:r[3])
            if not one:continue
            ax.plot([r[3] for r in one],[100*r[4]/r[5] for r in one],marker="o",
                    color=color,linestyle="--" if method=="Mixer with regular chunks" else "-",label=method)
        ticks=sorted({r[3] for r in subset})
        ax.set_xticks(ticks,[f"{t:,}" for t in ticks]);ax.set_xlim(min(ticks)*.84,max(ticks)*1.06)
        ax.set_xlabel("Training updates");ax.set_title(title,loc="left",fontsize=12)
        ax.set_ylim(-3,100);ax.yaxis.set_major_formatter(PercentFormatter(100))
        ax.grid(axis="y",alpha=.2);ax.spines[["right","top"]].set_visible(False)
        ax.legend(fontsize=8,loc="upper left",frameon=False)
    axes[0].set_ylabel("Official task completion")
    fig.suptitle("Previously measured training curves",fontsize=15)
    for ext in ("png","pdf"):
        fig.savefig(dest/f"historical.{ext}",dpi=170)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data_root",type=Path);build(p.parse_args().data_root)
