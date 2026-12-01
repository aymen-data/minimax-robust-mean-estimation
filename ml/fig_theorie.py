"""Trace l'expression du théorème 8.1. Dépendance : matplotlib (>= 3.8)."""
from math import isclose, log
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

OUT = Path(__file__).resolve().parent
N = 100
R = 2
TRACE = 8
K_EXAMPLE = 20
PROFILES = [
    ("Disque · (7, 1)", [7, 1], "#A54127", "-"),
    ("Disque · (4, 4)", [4, 4], "#196388", "--"),
    ("Boule 16D · 16 × 0,5", [0.5] * 16, "#327C64", "-."),
]

def rate(k, spectrum):
    """Renvoie échantillonnage, contamination, taux plafonné."""
    if not 0 <= 2*k < N or int(k) != k:
        raise ValueError("k doit être un entier avec 0 <= 2k < N.")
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
    fig.text(.08,.94,"À bruit total fixé, la concentration du bruit change le taux",
             fontsize=17, fontweight="bold", va="top")
    fig.text(.08,.865,"100 observations  ·  rayon 2  ·  somme des variances égale à 8",
             color="#475967",fontsize=11.5, va="top")
    ax.set_title("Effet des remplacements",loc="left", pad=14, fontweight="bold")
    bx.set_title("Décomposition pour k = 20",loc="left",pad=14,fontweight="bold",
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
    ax.text(1,4.045,"Plafond du rayon : 4",fontsize=9,color="#59636A",va="bottom")
    for title, spectrum, color, style in PROFILES:
        values=[rate(k,spectrum)[2] for k in budgets]
        ax.plot(budgets,values,ls=style,color=color,lw=2.45,label=title)
        ax.scatter(K_EXAMPLE,values[K_EXAMPLE],color=color,s=23,zorder=4,edgecolor="white",lw=.5)
    ax.set(xlim=(0,50),ylim=(0,4.42),xticks=[0,10,20,30,40,49],
           yticks=[0,1,2,3,4],xlabel="Nombre de relevés remplacés",ylabel="Expression du taux")
    ax.legend(loc="upper left",bbox_to_anchor=(-.01,.88),frameon=False,fontsize=9.4,
              handlelength=2.8,labelspacing=.62)
    for i,(title,spectrum,color,_) in enumerate(PROFILES):
        a,d,total=rate(K_EXAMPLE,spectrum)
        y=2-i
        bx.barh(y,a,height=.235,color="#96ACB7")
        bx.barh(y,d,left=a,height=.235,color=color)
        bx.text(0,y+.23,title,va="bottom",fontsize=10)
        bx.text(total+.010,y,f"{total:.3f}".replace(".",","),va="center",fontsize=10,
                color="#243845",fontweight="bold")
    bx.set(xlim=(0,.64),ylim=(-.40,2.52),yticks=[],xticks=[0,.2,.4,.6],
           xlabel="Échantillonnage + contamination")
    bx.xaxis.set_major_formatter(FuncFormatter(lambda x,_: f"{x:.1f}".replace(".",",")))
    bx.grid(axis="x",color="#E1E7E9",lw=.8)
    fig.text(.08,.09,"En gris : terme d’échantillonnage commun, 8/60 = 0,133. En couleur : terme de contamination.",
             fontsize=10,color="#334A57",va="center")
    fig.text(.08,.045,"Les courbes relient des budgets entiers. Le risque minimax est encadré par des multiples universels de ce taux.",
             fontsize=9.6,color="#475967",va="center")
    for ext in ("pdf","png"):
        fig.savefig(OUT/f"fig_theorie.{ext}",dpi=185,facecolor="white")
    plt.close(fig)

if __name__ == "__main__":
    assert all(isclose(sum(spectrum),TRACE) for _,spectrum,_,_ in PROFILES)
    for (_, spectrum, _, _), expected in zip(PROFILES,[.5563645079878108,.3750654331358919,.16354984580865314]):
        assert isclose(rate(K_EXAMPLE,spectrum)[2],expected)
        assert rate(0,spectrum)[2] == .08 and rate(49,spectrum)[2] == 4
    render()
