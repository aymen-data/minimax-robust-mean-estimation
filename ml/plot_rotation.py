"""Plot paired changes of test accuracy across in-block rotations, in FR and EN."""
import argparse
import csv
import math
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator

LANG = {
    "fr": dict(
        title="Effet du choix des axes sur la reconnaissance des chiffres",
        subtitle="1 797 chiffres de test  ·  19 angles  ·  24 tirages par scénario contaminé",
        panels=["Étiquettes intactes", "Échanges cycliques", "Échanges mélangés"],
        levels=["0 échange par classe", "150 échanges sur 376", "150 échanges sur 376"],
        mean="Moyenne", coordinate_median="Médiane par coordonnée",
        directional_median="Médianes directionnelles", xlabel="Angle de rotation (degrés)",
        ylabel="Écart à 0° (points)", absolute="Réussite (%)",
        note="En haut, les échelles verticales diffèrent selon le scénario. En bas, l’échelle des écarts est commune."),
    "en": dict(
        title="How the choice of axes affects digit recognition",
        subtitle="1,797 test digits  ·  19 angles  ·  24 draws per contaminated scenario",
        panels=["Intact labels", "Cyclic exchanges", "Mixed exchanges"],
        levels=["0 exchanges per class", "150 exchanges out of 376", "150 exchanges out of 376"],
        mean="Mean", coordinate_median="Coordinatewise median",
        directional_median="Directional medians", xlabel="Rotation angle (degrees)",
        ylabel="Change from 0° (points)", absolute="Accuracy (%)",
        note="Top panels use a separate accuracy scale for each scenario. Bottom panels use a common scale for differences."),
}
STYLES = {
    "mean": ("#A34C13", "-", None),
    "coordinate_median": ("#6E6291", "--", "s"),
    "directional_median": ("#007975", "-", "o"),
}


def plot(source, dest, lang):
    terms = LANG[lang]
    with source.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    mpl.rcParams.update({
        "font.family":"DejaVu Sans", "font.size":10.3, "text.color":"#192e39",
        "axes.labelcolor":"#223947", "xtick.color":"#405664", "ytick.color":"#405664",
        "pdf.fonttype":42, "figure.facecolor":"white", "axes.facecolor":"white",
        "axes.spines.top":False, "axes.spines.right":False,
    })
    data = [float(r["delta_points"]) for r in rows]
    step = .25 if max(data)-min(data) < 1.5 else .5
    lo = step*math.floor((min(data)-.09)/step)
    hi = step*math.ceil((max(data)+.09)/step)
    fig, grid = plt.subplots(2, 3, sharex="col", figsize=(9.1, 5.85))
    fig.subplots_adjust(left=.092, right=.98, top=.745, bottom=.192, wspace=.224, hspace=.27)
    fig.text(.092,.967,terms["title"],weight="bold",fontsize=14.4,va="top")
    fig.text(.092,.905,terms["subtitle"],fontsize=10.3,va="top",c="#405664")
    for j,case in enumerate(["clean","cyclic","mixed"]):
        top, bottom = grid[:,j]
        top.text(0,1.28,terms["panels"][j], transform=top.transAxes,weight="bold",fontsize=11.2)
        top.text(0,1.105,terms["levels"][j],transform=top.transAxes,fontsize=9.2,color="#405664")
        for method, (color,linestyle,marker) in STYLES.items():
            values = sorted((r for r in rows if r["scenario"] == case and r["method"] == method),
                            key=lambda r:int(r["angle_degrees"]))
            for ax,column,k in [(top,"accuracy_mean",100), (bottom,"delta_points",1)]:
                ax.plot([int(r["angle_degrees"]) for r in values],
                        [k*float(r[column]) for r in values],
                        color=color,ls=linestyle,marker=marker,ms=3.6,lw=1.7,mew=.55,
                        markeredgecolor="white",markevery=2,label=terms[method])
        absolute = [100*float(r["accuracy_mean"]) for r in rows if r["scenario"]==case]
        abs_step = .25 if max(absolute)-min(absolute)<1.2 else 5
        top.set_ylim(abs_step*math.floor((min(absolute)-.035)/abs_step),
                     abs_step*math.ceil((max(absolute)+.035)/abs_step))
        top.yaxis.set_major_locator(MultipleLocator(abs_step))
        bottom.set_ylim(lo,hi)
        bottom.yaxis.set_major_locator(MultipleLocator(step))
        for ax in (top,bottom):
            ax.set_xlim(-2,92)
            ax.set_xticks([0,30,60,90])
            if lang=="fr":
                ax.yaxis.set_major_formatter(FuncFormatter(lambda t,_:f"{t:g}".replace(".",",")))
            else:
                ax.yaxis.set_major_formatter(FuncFormatter(lambda t,_:f"{t:g}"))
            ax.set_axisbelow(True)
            ax.grid(axis="y",color="#d8e2e6",lw=.7)
            ax.spines["left"].set_color("#b7c7cc")
            ax.spines["bottom"].set_color("#92a4ad")
            ax.tick_params(labelsize=8.8)
    grid[0,0].set_ylabel(terms["absolute"],fontsize=9.6)
    grid[1,0].set_ylabel(terms["ylabel"],fontsize=9.6)
    fig.text(.535,.118,terms["xlabel"],ha="center",fontsize=9.7)
    handles,labels=grid[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.535,.044),
               ncol=3,frameon=False,fontsize=9.4,handlelength=2.4,columnspacing=2.0)
    fig.text(.092,.014,terms["note"],fontsize=8.5,c="#405664")
    fig.savefig(dest/f"fig_rotation_{lang}.pdf",metadata={"Title":terms["title"]})
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=Path("."))
    parser.add_argument("--output-dir",type=Path,default=Path("."))
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    for lang in LANG:
        plot(args.data_dir/"rotation_summary.csv",args.output_dir,lang)
