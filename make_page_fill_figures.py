"""Transfer-strategy training curves and per-grade recall table.

  ieee_tl/figures/strategy_curves.png       validation QWK per epoch by transfer strategy
Prints: per-grade recall by strategy.
Usage: python make_page_fill_figures.py
"""
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

HERE = Path(__file__).resolve().parent
T = HERE / "tl_results_download" / "tl_results"
CL = ["No_DR", "Mild", "Moderate", "Severe", "Proliferate_DR"]
INK_2, MUTED, GRID, AXIS = "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
plt.rcParams.update({"font.size": 6.5, "axes.edgecolor": AXIS, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelcolor": INK_2})


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, linewidth=0.5, zorder=0)


def strategy_curves_and_recall():
    names = {"scratch": ("Scratch", "#898781"), "frozen": ("Frozen", "#eb6834"), "partial": ("Partial", "#1baf7a"),
             "full": ("Full", "#2a78d6")}
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.65), sharey=True)
    for ax, arch, title in zip(axes, ["resnet50", "efficientnet_b0"], ["ResNet-50", "EfficientNet-B0"]):
        for st, (lab, c) in names.items():
            for k, s in enumerate([42, 43, 44]):
                h = pd.read_csv(T / f"history_{arch}__{st}__seed{s}.csv")
                ax.plot(h.epoch, h.qwk, color=c, lw=0.85, alpha=0.85, label=lab if k == 0 else None, zorder=3)
                b = h.loc[h.score.idxmax()]
                ax.scatter([b.epoch], [b.qwk], s=7, color=c, zorder=4)
        ax.set_title(title, fontsize=6.5, color=INK_2)
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_xlabel("Epoch")
        style(ax)
    axes[0].set_ylabel("Validation QWK")
    axes[1].legend(loc="lower right", frameon=False, fontsize=5.4, handlelength=1.2)
    fig.tight_layout(pad=0.2)
    fig.savefig(HERE / "ieee_tl" / "figures" / "strategy_curves.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    p = pd.read_csv(glob.glob(str(T / "test_predictions_*.csv"))[0])
    y = p.label.map(CL.index).values
    print("Per-grade recall by strategy (mean over seeds) and share of errors >=2 grades:")
    for arch in ["resnet50", "efficientnet_b0"]:
        for st in names:
            rec, far, err = [], 0, 0
            for s in [42, 43, 44]:
                pr = p[f"{arch}__{st}__seed{s}"].map(CL.index).values
                c = confusion_matrix(y, pr, labels=range(5))
                rec.append(np.diag(c) / c.sum(1))
                far += (np.abs(y - pr) >= 2).sum()
                err += (y != pr).sum()
            print(f"  {arch:16s} {st:8s} recall {np.round(np.mean(rec, 0), 2).tolist()}  far-error share {far / err:.2f}")
    best = {}
    for f in glob.glob(str(T / "history_*.csv")):
        n = Path(f).stem.replace("history_", "")
        h = pd.read_csv(f)
        best[n] = (int(h.loc[h.score.idxmax()].epoch), len(h))
    print("Best epoch / epochs run:", best)


if __name__ == "__main__":
    strategy_curves_and_recall()
