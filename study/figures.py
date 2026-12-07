"""Publication figures, derived from checked-in aggregate CSVs."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from .data import RESULTS

OUT = Path("report/figures")
COLORS = {"uniform": "#aa4f2b", "taste": "#006e79"}
LABELS = {"count": "Rating count", "neighbors": "Item neighbors", "mf": "Explicit MF"}


def figures():
    OUT.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    v = pd.read_csv(RESULTS/"validation.csv")
    t = pd.read_csv(RESULTS/"test.csv")
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.15), sharey=True, layout="constrained")
    for ax, (model, title) in zip(axes, LABELS.items()):
        sub = v[v.model == model]
        base = sub[sub.policy == "base"].iloc[0]
        for p, color in COLORS.items():
            r = sub[sub.policy.isin(["base", p])].sort_values("dose")
            ax.plot(r.popularity, r.ndcg/base.ndcg, marker=".", color=color, lw=1.4)
            dose = t[(t.model == model)&(t.policy == p)].iloc[0].dose
            mark = r[np.isclose(r.dose, dose)].iloc[0]
            ax.scatter(mark.popularity, mark.ndcg/base.ndcg, s=85, facecolors="none",
                       edgecolors=color, linewidth=1.4)
        ax.axhline(.95, color="#606c72", ls="--", lw=.8)
        ax.set(xlabel="Mean list popularity", xlim=(0,1.02), ylim=(-.03,1.065), title=title)
        ax.grid(axis="y", alpha=.15)
    axes[0].set_ylabel("NDCG / baseline NDCG")
    fig.legend(handles=[Line2D([],[],color=COLORS["uniform"],label="Uniform"),
                        Line2D([],[],color=COLORS["taste"],label="Taste-scaled"),
                        Line2D([],[],marker="o",mfc="none",color="black",lw=0,label="Selected setting")],
               loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(OUT/"validation.pdf")
    plt.close(fig)

    c = pd.read_csv(RESULTS/"paired-intervals.csv")
    c = c[(c.model=="neighbors") & (c.reference=="base") & (c.group!="all")]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.85), layout="constrained")
    for ax, met, title in zip(axes, ["ndcg", "popularity"], ["Change in NDCG@10", "Change in mean list popularity"]):
        for j, (p,col) in enumerate(COLORS.items()):
            rows = c[(c.policy==p) & (c.metric==met)].set_index("group").loc[["lower","middle","upper"]]
            ax.errorbar(rows.delta, np.arange(3)+(-.10 if j==0 else .10),
                        xerr=[rows.delta-rows.lower,rows.upper-rows.delta],
                        fmt="o" if j==0 else "s", color=col, capsize=3, label=p)
        ax.axvline(0,color="#82888a",ls="--",lw=.8)
        ax.set(yticks=range(3), yticklabels=["Lower", "Middle", "Upper"], xlabel=title, ylim=(2.5,-.5))
        ax.grid(axis="x", alpha=.15)
    axes[0].set_ylabel("Training taste tertile")
    fig.legend(handles=[Line2D([],[],marker="o",color=COLORS["uniform"],label="Uniform"),
                        Line2D([],[],marker="s",color=COLORS["taste"],label="Taste-scaled")],
               loc="outside lower center",ncol=2,frameon=False)
    fig.savefig(OUT/"groups.pdf")
    plt.close(fig)


if __name__ == "__main__":
    figures()
