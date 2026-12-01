"""Plot held-out accuracy from the prototype experiment. Requires matplotlib."""
from pathlib import Path
import csv
import math
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator

import argparse
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data-dir", type=Path, default=Path.cwd())
parser.add_argument("--output-dir", type=Path, default=Path.cwd())
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)
with (args.data_dir / "accuracy_summary.csv").open(encoding="utf-8-sig", newline="") as handle:
    rows = list(csv.DictReader(handle))

styles = {
    "mean": ("Mean", "#a34c13", "o", "-"),
    "coordinate_median": ("Coordinatewise median", "#716b95", "s", ":"),
    "directional_median": ("Directional median", "#007976", "^", "--"),
}
cases = {
    "cyclic": "Cyclic label swaps",
    "mixed": "Mixed label swaps",
}
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": "#172c38",
    "axes.labelcolor": "#223947", "xtick.color": "#405664", "ytick.color": "#405664",
    "pdf.fonttype": 42, "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.spines.top": False, "axes.spines.right": False,
})
fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9.1, 4.85))
fig.subplots_adjust(left=.091, right=.978, top=.735, bottom=.235, wspace=.12)
fig.text(.09, .955, "Recognising digits with corrupted training labels",
         ha="left", va="top", fontweight="bold", fontsize=14)
fig.text(.09, .867, "Ten classes  ·  1,797 clean test images  ·  24 contamination draws",
         ha="left", va="top", color="#405664", fontsize=10)
envelope = [100*float(r[k]) for r in rows for k in ("accuracy_p10", "accuracy_p90")]
lower = max(0, 5*math.floor((min(envelope)-2)/5))
upper = min(100, 5*math.ceil((max(envelope)+2)/5))
fmt = FuncFormatter(lambda x, _: f"{x:.0f}")
for idx, (ax, (case, title)) in enumerate(zip(axes, cases.items())):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=8)
    for method, (name, col, mark, ls) in styles.items():
        data = sorted((r for r in rows if r["scenario"]==case and r["method"]==method),
                      key=lambda r: float(r["fraction"]))
        xs = [100*float(r["fraction"]) for r in data]
        avg = [100*float(r["accuracy_mean"]) for r in data]
        low = [100*float(r["accuracy_p10"]) for r in data]
        high = [100*float(r["accuracy_p90"]) for r in data]
        ax.fill_between(xs,low,high,color=col,alpha=.105,linewidth=0)
        ax.plot(xs, avg, label=name, c=col, ls=ls, marker=mark,
                ms=4.2, lw=1.9, markeredgewidth=.7, markeredgecolor="white")
    ax.spines["left"].set_color("#c0cbd0")
    ax.spines["bottom"].set_color("#8fa1ab")
    ax.grid(axis="y",c="#dee5e8",lw=.65)
    ax.set_axisbelow(True)
    ax.set_ylim(lower,upper)
    ax.set_xlim(-.8,40.8)
    ax.set_xticks([0,5,10,20,30,40])
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_locator(MultipleLocator(5 if upper-lower <=30 else 10))
    ax.set_xlabel("Nominal label contamination per class (%)", fontsize=9)
    ax.tick_params(labelsize=9)
axes[0].set_ylabel("Correctly classified test images (%)", fontsize=9)
handles, labels=axes[0].get_legend_handles_labels()
fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.52,.064),ncol=3,
           frameon=False,fontsize=9.2,handlelength=2.6,columnspacing=1.65)
fig.text(.09,.024,"Lines show the mean across draws. Bands span the 10th to 90th percentiles.",
         fontsize=8, color="#405664")
fig.savefig(args.output_dir / "fig_classification.pdf", metadata={"Title": "Digit classification with corrupted training labels"})
plt.close(fig)
