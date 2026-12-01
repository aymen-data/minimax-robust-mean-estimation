"""Produce bilingual four-method accuracy plots from four_method_summary.csv."""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator

STYLES = {
    "mean": ("#a04a1d", "-", "o"),
    "coordinate_median": ("#68598b", (0,(2,2)), "s"),
    "directional_median": ("#007569", (0,(6,2)), "^"),
    "geometric_median": ("#34679f", (0,(7,2,2,2)), "D"),
}
LEX = {
    "fr": {
        "title": "Reconnaissance de chiffres avec des étiquettes faussées",
        "sub": "1 797 images de test  ·  dix classes  ·  24 tirages de contamination",
        "scenarios": ("Échanges cycliques", "Échanges mélangés"),
        "ylabel":"Images bien classées (%)", "xlabel":"Étiquettes faussées par classe (%)",
        "methods":["Moyenne", "Médiane par coordonnée", "Médianes directionnelles", "Médiane géométrique"],
        "foot":"Lignes : moyennes. Bandes : 10ᵉ–90ᵉ centiles des tirages. Chaque panneau a sa propre échelle verticale.",
    },
    "en": {
        "title":"Digit recognition with corrupted training labels",
        "sub":"1,797 test images  ·  ten classes  ·  24 contamination draws",
        "scenarios":("Cyclic exchanges","Mixed exchanges"),
        "ylabel":"Correct classifications (%)","xlabel":"Corrupted labels per class (%)",
        "methods":["Mean","Coordinatewise median","Directional medians","Geometric median"],
        "foot":"Lines show means. Bands span the 10th–90th percentiles of draws. Vertical scales differ between panels.",
    }
}


def plot(path, output_dir):
    output_dir=Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    with Path(path).open(encoding="utf-8-sig",newline="") as handle:
        rows=list(csv.DictReader(handle))
    mpl.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"font.size":10,
                         "text.color":"#1a3440","axes.labelcolor":"#2f4958",
                         "xtick.color":"#3e545d","ytick.color":"#3e545d"})
    for lang,terms in LEX.items():
        fig,axes=plt.subplots(1,2,figsize=(9.5,4.7))
        fig.subplots_adjust(left=.076,right=.975,top=.725,bottom=.235,wspace=.265)
        fig.text(.076,.947,terms["title"],va="top",weight="bold",size=15)
        fig.text(.076,.86,terms["sub"],va="top",size=10.3,color="#435a61")
        for index,(ax,scenario,title) in enumerate(zip(axes,("cyclic","mixed"),terms["scenarios"])):
            ax.set_title(title,loc="left",size=11.5,pad=8,weight="bold")
            for name,(method,(color,style,marker)) in zip(terms["methods"],STYLES.items()):
                data=sorted((r for r in rows if r["method"]==method and r["scenario"]==scenario),
                            key=lambda r:float(r["fraction"]))
                assert len(data)==6
                x=[100*float(r["fraction"]) for r in data]
                mean=[float(r["accuracy_percent"]) for r in data]
                lo=[float(r["p10_percent"]) for r in data]
                hi=[float(r["p90_percent"]) for r in data]
                ax.fill_between(x,lo,hi,color=color,alpha=.10,linewidth=0)
                ax.plot(x,mean,color=color,ls=style,label=name,marker=marker,
                        linewidth=1.65,markersize=3.9,markeredgecolor="white",markeredgewidth=.45)
            ax.set_xlim(-.7,40.7)
            ax.set_xticks([0,5,10,20,30,40])
            if index==0:
                ax.set_ylim(60,90)
                ax.set_ylabel(terms["ylabel"],fontsize=9.6)
                ax.yaxis.set_major_locator(MultipleLocator(5))
            else:
                ax.set_ylim(84.4,87.55)
                ax.yaxis.set_major_locator(MultipleLocator(.5))
                if lang=="fr":
                    ax.yaxis.set_major_formatter(FuncFormatter(lambda y,_:f"{y:g}".replace(".",",")))
            ax.set_xlabel(terms["xlabel"],fontsize=9.5)
            ax.tick_params(labelsize=9)
            ax.grid(axis="y",color="#dbe3e6",linewidth=.7)
            ax.set_axisbelow(True)
            ax.spines[["top","right"]].set_visible(False)
            ax.spines["left"].set_color("#a2b2b8")
            ax.spines["bottom"].set_color("#a2b2b8")
        handles,leg=axes[0].get_legend_handles_labels()
        fig.legend(handles,leg,loc="lower center",bbox_to_anchor=(.52,.054),ncol=4,
                   fontsize=8.7,frameon=False,handlelength=2.3,columnspacing=1.2)
        fig.text(.076,.018,terms["foot"],fontsize=8.2,color="#42555e")
        fig.savefig(output_dir/f"fig_classification_4_{lang}.pdf",metadata={"Title":terms["title"]})
        fig.savefig(output_dir/f"fig_classification_4_{lang}.png",dpi=160)
        plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary",type=Path,default=Path("four_method_summary.csv"))
    p.add_argument("--output-dir",type=Path,default=Path("."))
    args=p.parse_args()
    plot(args.summary,args.output_dir)
