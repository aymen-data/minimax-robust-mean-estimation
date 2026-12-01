"""Draw the three spectra and two contamination directions for the Gaussian benchmark."""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter


TEXT={
    "fr": dict(title="Estimer un centre gaussien sur une boule",
               subtitle="101 observations  ·  200 échantillons appariés  ·  rayon 3  ·  covariance effective de trace 8",
               mean="Moyenne",coordinate="Médiane coordonnée",geometric="Médiane géométrique",
               directional="Médianes directionnelles",axis="Attaque axiale",diagonal="Attaque diagonale",
               xlabel="Nombre de remplacements",ylabel="Erreur quadratique moyenne",
               note="Les traits verticaux représentent une erreur-type de Monte-Carlo. L’échelle verticale est logarithmique."),
    "en": dict(title="Estimating a Gaussian centre on a ball",
               subtitle="101 observations  ·  200 paired samples  ·  radius 3  ·  effective covariance with trace 8",
               mean="Mean",coordinate="Coordinatewise median",geometric="Geometric median",
               directional="Directional medians",axis="Axial attack",diagonal="Diagonal attack",
               xlabel="Number of replacements",ylabel="Mean squared error",
               note="Vertical bars show one Monte Carlo standard error. The vertical scale is logarithmic."),
}
SPECTRA=(("flat","(2, 2, 2, 2)"),("paired","(3, 3, 1, 1)"),("skewed","(4, 3, ¾, ¼)"))
STYLE={"mean":("#a34c13","o","-"),"coordinate":("#73648e","s","--"),
       "geometric":("#285e95","D","-."),"directional":("#00806f","^","-")}


def plot(input_csv, output, lang):
    with Path(input_csv).open(newline="",encoding="utf-8") as file:
        rows=list(csv.DictReader(file))
    n=int(rows[0]["n"])
    msg=TEXT[lang]
    mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":10,
                         "axes.spines.right":False,"axes.spines.top":False,
                         "pdf.fonttype":42,"text.color":"#183541","axes.labelcolor":"#183541",
                         "xtick.color":"#405763","ytick.color":"#405763"})
    fig,axes=plt.subplots(2,3,figsize=(9.2,5.4),sharex=True,sharey=True)
    fig.subplots_adjust(left=.11,right=.976,top=.764,bottom=.216,wspace=.15,hspace=.42)
    fig.text(.11,.972,msg["title"],ha="left",va="top",fontsize=15,weight="bold")
    fig.text(.11,.893,msg["subtitle"].replace("200 ",f"{n} "),fontsize=10.4,color="#405763")
    ticks=[.05,.1,.2,.5,1,2,5,10,20]
    vals=[float(r["mean_loss"]) for r in rows]
    for i,attack in enumerate(["axis","diagonal"]):
        for j,(spectrum,label) in enumerate(SPECTRA):
            ax=axes[i,j]
            ax.set_yscale("log")
            ax.set_ylim(min(vals)*.74,max(vals)*1.35)
            ax.yaxis.set_major_locator(FixedLocator(ticks))
            ax.yaxis.set_major_formatter(FuncFormatter(
                lambda x,pos:f"{x:g}".replace(".",",") if lang=="fr" else f"{x:g}"))
            ax.tick_params(which="minor",length=0)
            ax.set_axisbelow(True)
            ax.grid(axis="y",color="#dce6e8",linewidth=.65)
            ax.set_title(f"{msg[attack]}  ·  {label}",fontsize=9.1,weight="bold",loc="left",pad=6)
            for method,(color,marker,line) in STYLE.items():
                group=sorted((r for r in rows if r["spectrum"]==spectrum and
                              r["attack"]==attack and r["method"]==method),key=lambda r:int(r["k"]))
                ax.errorbar([int(r["k"]) for r in group],[float(r["mean_loss"]) for r in group],
                            yerr=[float(r["mcse"]) for r in group],ls=line,color=color,marker=marker,
                            markerfacecolor="white",markeredgewidth=.9,ms=4.6,capsize=2,lw=1.45,
                            label=msg[method])
            ax.spines["bottom"].set_color("#9baeb6")
            ax.spines["left"].set_color("#cad6da")
            ax.tick_params(labelsize=9)
            ax.set_xticks([0,20,45])
            ax.set_xlim(-1.5,46.5)
    fig.text(.027,.52,msg["ylabel"],rotation=90,va="center",ha="center",fontsize=10)
    fig.text(.54,.137,msg["xlabel"],ha="center",fontsize=10)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="center",bbox_to_anchor=(.53,.084),
               fontsize=9.2,ncol=4,frameon=False,columnspacing=1.25)
    fig.text(.11,.018,msg["note"],fontsize=8.1,color="#405763")
    target=Path(output)
    target.mkdir(parents=True,exist_ok=True)
    name=target/("fig_gaussian_"+lang)
    fig.savefig(name.with_suffix(".pdf"),metadata={"Title":msg["title"]})
    fig.savefig(name.with_suffix(".png"),dpi=170)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=Path("."))
    parser.add_argument("--output",type=Path,default=Path("."))
    args=parser.parse_args()
    for lang in ("fr","en"):
        plot(args.data_dir/"gauss_summary.csv",args.output,lang)
