"""Page-6 additions, from saved per-run outputs only (no new training).

1. Referable DR (grade >= Moderate) and calibration by transfer strategy, as-acquired inputs, from the
   Acquisition_Shortcut_DR v2 run (shortcut_download_v2/shortcut_results/shortcut_results.csv): APTOS test
   sensitivity, specificity, AUC, top-label ECE; IDRiD (cropped) QWK, AUC, ECE. Mean and s.d. over seeds 42-44.
2. Seed agreement by transfer strategy, from the Transfer_Learning_Strategies_DR run
   (tl_results_download/tl_results/test_predictions_*.csv): share of the 531 test images given the same
   grade by all three seeds, Fleiss' kappa across seeds, and accuracy on images where the seeds agree vs.
   disagree (disagree = mean accuracy of the three seeds on those images).

Outputs: ieee_tl/figures/seed_agreement.png, tl_results_download/tl_extra_numbers.json
Usage: python make_tl_page_fill_v2.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CL = ["No_DR", "Mild", "Moderate", "Severe", "Proliferate_DR"]
ARCHS = ["resnet50", "efficientnet_b0"]
NAME = {"resnet50": "ResNet-50", "efficientnet_b0": "EfficientNet-B0"}
STRATS = ["scratch", "frozen", "partial", "full"]
SEEDS = [42, 43, 44]
COL = {"resnet50": "#2a78d6", "efficientnet_b0": "#eb6834"}
INK_2, MUTED, GRID, AXIS = "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
plt.rcParams.update({"font.size": 6.5, "axes.edgecolor": AXIS, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelcolor": INK_2})


def fleiss(m):
    n = m.shape[1]
    cnt = np.stack([(m == k).sum(1) for k in range(len(CL))], 1)
    p_obs = ((cnt * (cnt - 1)).sum(1) / (n * (n - 1))).mean()
    pj = cnt.sum(0) / cnt.sum()
    return float((p_obs - (pj ** 2).sum()) / (1 - (pj ** 2).sum()))


def main():
    out = {}
    r = pd.read_csv(HERE / "shortcut_download_v2" / "shortcut_results" / "shortcut_results.csv")
    o = r[r.input.eq("original") & r.seed.isin(SEEDS)]
    cols = ["test_ref_sens", "test_ref_spec", "test_ref_auc", "test_ece", "ext_crop_qwk", "ext_crop_ref_auc",
            "ext_crop_ece"]
    g = o.groupby(["arch", "strategy"])[cols]
    out["referable_mean"] = {f"{a}|{s}": v for (a, s), v in g.mean().round(3).to_dict("index").items()}
    out["referable_sd"] = {f"{a}|{s}": v for (a, s), v in g.std().round(3).to_dict("index").items()}

    pf = next((HERE / "tl_results_download" / "tl_results").glob("test_predictions_*.csv"))
    p = pd.read_csv(pf)
    y = p.label.map(CL.index).values
    agree = {}
    for a in ARCHS:
        for s in STRATS:
            m = np.stack([p[f"{a}__{s}__seed{k}"].map(CL.index).values for k in SEEDS], 1)
            same = (m == m[:, [0]]).all(1)
            agree[f"{a}|{s}"] = {"all_agree": round(float(same.mean()), 3), "fleiss": round(fleiss(m), 3),
                                 "n_disagree": int((~same).sum()),
                                 "acc_agree": round(float((m[same, 0] == y[same]).mean()), 3),
                                 "acc_disagree": round(float((m[~same] == y[~same, None]).mean()), 3)}
    out["seed_agreement"] = agree

    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.45))
    x = np.arange(len(STRATS))
    w = 0.36
    for i, a in enumerate(ARCHS):
        vals = [agree[f"{a}|{s}"]["all_agree"] for s in STRATS]
        axes[0].plot(x, vals, "-o", color=COL[a], ms=3, lw=0.9, label=NAME[a], zorder=3)
        for j, a2 in enumerate([agree[f"{a}|{s}"] for s in STRATS]):
            axes[1].plot([j + (i - 0.5) * w] * 2, [a2["acc_disagree"], a2["acc_agree"]], color=COL[a], lw=0.9,
                         zorder=3)
            axes[1].scatter(j + (i - 0.5) * w, a2["acc_agree"], s=9, color=COL[a], zorder=4)
            axes[1].scatter(j + (i - 0.5) * w, a2["acc_disagree"], s=9, facecolor="white", edgecolor=COL[a],
                            linewidth=0.8, zorder=4)
    axes[0].set_ylim(0.6, 1.0)
    axes[0].set_ylabel("All three seeds agree")
    axes[1].set_ylim(0.2, 1.0)
    axes[1].set_ylabel("Accuracy")
    axes[1].scatter([], [], s=9, color=INK_2, label="seeds agree")
    axes[1].scatter([], [], s=9, facecolor="white", edgecolor=INK_2, label="seeds disagree")
    axes[1].legend(frameon=False, fontsize=5.2, loc="lower center", ncol=2, handletextpad=0.1, columnspacing=0.6)
    axes[0].legend(frameon=False, fontsize=5.2, loc="lower right", handlelength=1.2)
    for ax, t in zip(axes, ["(a) Prediction agreement", "(b) Accuracy by agreement"]):
        ax.set_xticks(x)
        ax.set_xticklabels([s.capitalize() for s in STRATS], fontsize=5.6)
        ax.set_title(t, fontsize=6.6, color=INK_2, pad=2)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color=GRID, linewidth=0.5, zorder=0)
    fig.tight_layout(pad=0.2, w_pad=0.8)
    fig.savefig(HERE / "ieee_tl" / "figures" / "seed_agreement.png", dpi=300, bbox_inches="tight",
                pad_inches=0.02)
    (HERE / "tl_results_download" / "tl_extra_numbers.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["seed_agreement"], indent=0))


if __name__ == "__main__":
    main()
