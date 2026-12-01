"""Plot the rate expression in Theorem 8.1. Requires Matplotlib (>= 3.8)."""
from math import isclose, log
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

import argparse
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output-dir", type=Path, default=Path.cwd())
output_dir = parser.parse_args().output_dir
output_dir.mkdir(parents=True, exist_ok=True)
N = 100
R = 2
TRACE = 8
K_EXAMPLE = 20
PROFILES = [
    ("Disk · (7, 1)", [7, 1], "#A54127", "-"),
    ("Disk · (4, 4)", [4, 4], "#196388", "--"),
    ("16D ball · 16 × 0.5", [0.5] * 16, "#327C64", "-."),
]

def rate(k, spectrum):
    """Return sampling term, contamination term and capped rate."""
    if not 0 <= 2*k < N or int(k) != k:
        raise ValueError("k must be an integer satisfying 0 <= 2k < N.")
    m = N - 2*k
    sampling = sum(spectrum) / m
    contamination = max(spectrum) * (k/N)**2 * (1 + log(N/m))
    return sampling, contamination, min(R**2, sampling + contamination)

def render():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.labelsize": 11, "axes.titlesize": 13, "pdf.fonttype": 42,
        "axes.labelcolor": "#273948", "text.color": "#152C3B",
        "xtick.color": "#475967", "ytick.color": "#475967",
    })
    fig = plt.figure(figsize=(10.1, 4.95), facecolor="white")
    axes = fig.add_gridspec(1, 2, left=.08, right=.976, bottom=.232, top=.73,
                           wspace=.30, width_ratios=[1.28, 1.0])
    ax = fig.add_subplot(axes[0])
    bx = fig.add_subplot(axes[1])
    fig.text(.08,.94,"Concentrating a fixed noise variance changes the rate",
             fontsize=17, fontweight="bold", va="top")
    fig.text(.08,.865,"100 observations  ·  radius 2  ·  total variance 8",
             color="#475967",fontsize=11.5, va="top")
    ax.set_title("Effect of replacing observations",loc="left", pad=14, fontweight="bold")
    bx.set_title("Rate components at k = 20",loc="left",pad=14,fontweight="bold",
                 fontsize=12.3)

    budgets=list(range((N-1)//2+1))
    for axis in (ax,bx):
        for side in ("top","right","left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color("#B3C2C9")
        axis.tick_params(axis="both",length=0,pad=6)
        axis.set_axisbelow(True)
    ax.grid(axis="y",color="#DDE5E8",lw=.8)
    ax.axhline(R*R, color="#71797D",ls=(0,(1,3)),lw=1.35)
    ax.text(1,4.045,"Squared-radius cap = 4",fontsize=9,color="#59636A",va="bottom")
    for title, spectrum, color, style in PROFILES:
        values=[rate(k,spectrum)[2] for k in budgets]
        ax.plot(budgets,values,ls=style,color=color,lw=2.45,label=title)
        ax.scatter(K_EXAMPLE,values[K_EXAMPLE],color=color,s=23,zorder=4,edgecolor="white",lw=.5)
    ax.set(xlim=(0,50),ylim=(0,4.42),xticks=[0,10,20,30,40,49],
           yticks=[0,1,2,3,4],xlabel="Number of replaced observations",ylabel="Rate expression")
    ax.legend(loc="upper left",bbox_to_anchor=(-.01,.88),frameon=False,fontsize=9.4,
              handlelength=2.8,labelspacing=.62)
    for i,(title,spectrum,color,_) in enumerate(PROFILES):
        a,d,total=rate(K_EXAMPLE,spectrum)
        y=2-i
        bx.barh(y,a,height=.235,color="#96ACB7")
        bx.barh(y,d,left=a,height=.235,color=color)
        bx.text(0,y+.23,title,va="bottom",fontsize=10)
        bx.text(total+.010,y,f"{total:.3f}",va="center",fontsize=10,
                color="#243845",fontweight="bold")
    bx.set(xlim=(0,.64),ylim=(-.40,2.52),yticks=[],xticks=[0,.2,.4,.6],
           xlabel="Sampling + contamination")
    bx.xaxis.set_major_formatter(FuncFormatter(lambda x,_: f"{x:.1f}"))
    bx.grid(axis="x",color="#E1E7E9",lw=.8)
    fig.text(.08,.09,"The grey bars give the common sampling term (8/60 ≈ 0.133). The coloured bars give the contamination term.",
             fontsize=10,color="#334A57",va="center")
    fig.text(.08,.045,"The lines connect integer budgets. Universal multiples of the displayed rate bound the minimax risk.",
             fontsize=9.6,color="#475967",va="center")
    fig.savefig(output_dir / "fig_theorie.pdf", facecolor="white",
                metadata={"Title": "Noise concentration and the minimax rate on a ball"})
    plt.close(fig)

if __name__ == "__main__":
    assert all(isclose(sum(spectrum),TRACE) for _,spectrum,_,_ in PROFILES)
    for (_, spectrum, _, _), expected in zip(PROFILES,[.5563645079878108,.3750654331358919,.16354984580865314]):
        assert isclose(rate(K_EXAMPLE,spectrum)[2],expected)
        assert rate(0,spectrum)[2] == .08 and rate(49,spectrum)[2] == 4
    render()
