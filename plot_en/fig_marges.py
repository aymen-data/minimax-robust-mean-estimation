"""Plot changes in prediction by initial distance margin. Requires Matplotlib."""
import csv
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

import argparse
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data-dir", type=Path, default=Path.cwd())
parser.add_argument("--output-dir", type=Path, default=Path.cwd())
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)

def decimal(x, digits=1):
    return f"{x:.{digits}f}"

def render():
    with (args.data_dir / "marge_resume.csv").open(encoding="utf-8-sig", newline="") as f:
        raw = list(csv.DictReader(f))
    data = {(r["scenario"], int(r["quartile"])): r for r in raw}
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "pdf.fonttype": 42,
        "text.color": "#172C38", "axes.labelcolor": "#263F4E",
        "xtick.color": "#354E5B", "ytick.color": "#354E5B",
    })
    fig,ax=plt.subplots(figsize=(9.15,4.55))
    fig.subplots_adjust(left=.10,right=.975,top=.71,bottom=.239)
    fig.text(.10,.955,"Predictions change most often at small initial margins",
             ha="left",va="top",weight="bold",fontsize=14.1)
    fig.text(.10,.868,"Directional medians  ·  112 of 376 observations replaced per class  ·  24 draws",
             ha="left",va="top",color="#405664",fontsize=10.1)
    groups = [1,2,3,4]
    for case, name, c, shift, hatch in [
        ("cyclic","Cyclic label swaps","#196388",-.17,""),
        ("mixed","Mixed label swaps","#AC5837",.17,"//")
    ]:
        positions=[q+shift for q in groups]
        rates=[100*float(data[case,q]["mean_change_rate"]) for q in groups]
        sds=[100*float(data[case,q]["sd_change_rate"]) for q in groups]
        assert len(data)==8 and len(rates)==4
        ax.bar(positions,rates,width=.29,label=name,color=c,edgecolor="white",hatch=hatch,
               linewidth=.6,zorder=2)
        for x,y,s in zip(positions,rates,sds):
            if s>0:
                ax.errorbar(x,y,yerr=s,color="#2C414E",lw=.85,capsize=3,zorder=3)
            else:
                ax.plot([x-.12,x+.12],[0,0],color=c,lw=2.1,clip_on=False,zorder=3)
            ax.text(x,y+s+1.0,decimal(y) if y else "0",color=c,ha="center",va="bottom",
                    weight="bold",fontsize=10)
    ax.set_xlim(.51,4.49)
    ax.set_ylim(0,42)
    ax.set_ylabel("Changed predictions (%)",fontsize=10.2)
    labels=[]
    for q in groups:
        row=data["cyclic",q]
        labels.append(f"Quartile {q}\n{decimal(float(row['gap_lower']),2)} to {decimal(float(row['gap_upper']),2)}")
    ax.set_xticks(groups,labels)
    ax.set_yticks([0,10,20,30,40])
    ax.grid(axis="y",lw=.7,color="#DDE4E7")
    ax.set_axisbelow(True)
    for side in ("top","right","left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#94A6AF")
    ax.tick_params(length=0,labelsize=9.2,pad=5)
    ax.legend(loc="upper right",bbox_to_anchor=(1,.985),ncol=2,frameon=False,
              handlelength=1.4,columnspacing=1.3,fontsize=9)
    fig.text(.10,.083,"The initial margin is the gap between the distances to the two closest centres before contamination.",
             fontsize=9.3,color="#405664")
    fig.text(.10,.038,"Bars show the mean across draws. Whiskers show one standard deviation on either side.",
             fontsize=9.3,color="#405664")
    fig.savefig(args.output_dir / "fig_marges.pdf", metadata={"Title": "Initial margins and changes in prediction"})
    plt.close(fig)

if __name__ == "__main__":
    render()
