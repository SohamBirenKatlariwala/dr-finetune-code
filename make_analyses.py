"""Statistics that are computed from the saved per-image predictions.

Writes (and prints) every number below to analysis_outputs/, so each can be checked against the paper:
  intervention_effects_bootstrap.csv   warp-minus-control effect, APTOS (Fig. effects)
  intervention_effects_by_grade.csv    the same effect by true DR grade (Table: by grade)
  idrid_intervention_bootstrap.csv     the intervention on external IDRiD images
  strategy_bootstrap.csv               paired bootstrap of strategy differences
  seed_ensemble.csv                    majority vote over seeds vs mean single seed
  seed_deferral.csv                    seed agreement and the deferral rule
  per_grade_recall.csv                 per-grade recall, share of errors two or more grades off
  referral_calibration.csv             referral sensitivity/specificity/AUC and ECE (Table: referral)
and confusion.png, deferral.png and reliability.png to ieee_tl/figures/.

Bootstrap: 2,000 image-level resamples, numpy default_rng(0) per estimate, 95% percentile interval;
for every resample each seed is scored and the seeds are averaged. The intervention tables saved with
the original runs (shortcut_download_v1/v2) are left untouched; their intervals came from an earlier
run of the bootstrap, and the script prints how far its recomputed intervals are from them.
Usage: python make_analyses.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score

HERE = Path(__file__).resolve().parent
V1 = HERE / "shortcut_download_v1"
V2 = HERE / "shortcut_download_v2"
TL = HERE / "tl_results_download"
OUT = HERE / "analysis_outputs"
CL = ["No_DR", "Mild", "Moderate", "Severe", "Proliferate_DR"]
SEEDS = (42, 43, 44)
B = 2000


def ci(diff):
    """diff: per-image values (already averaged over seeds). Returns 2.5 and 97.5 percentiles of the mean."""
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(diff), size=(B, len(diff)))
    return np.percentile(diff[idx].mean(1), [2.5, 97.5])


# ---------------------------------------------------------------- intervention, APTOS
def per_image(arch, st, inp):
    return [pd.read_csv(V1 / "shortcut_results" / "per_image" / f"{arch}__{st}__{inp}__seed{s}.csv").set_index("image")
            for s in SEEDS]


def intervention_aptos():
    rows, grades = [], []
    for arch in ("resnet50", "efficientnet_b0"):
        for st in ("full", "partial", "frozen"):
            for inp in ("original", "normalized"):
                ds = per_image(arch, st, inp)
                d0 = ds[0]
                fam = d0.family.astype(bool)
                dr = (d0.label != "No_DR") & ~fam          # DR images outside the No DR-only family
                nd = (d0.label == "No_DR") & fam           # family No DR images (reverse direction)
                W = np.stack([(d.loc[dr, "pred_to_family"] == "No_DR").values for d in ds]).astype(float)
                C = np.stack([(d.loc[dr, "pred_to_family_ctrl"] == "No_DR").values for d in ds]).astype(float)
                RW = np.stack([(d.loc[nd, "pred_to_full"] != "No_DR").values for d in ds]).astype(float)
                RC = np.stack([(d.loc[nd, "pred_to_full_ctrl"] != "No_DR").values for d in ds]).astype(float)
                lo, hi = ci((W - C).mean(0))
                rlo, rhi = ci((RW - RC).mean(0))
                rows.append(dict(arch=arch, strategy=st, input=inp, n=W.shape[1], warp=W.mean(), ctrl=C.mean(),
                                 effect=(W - C).mean(), lo=lo, hi=hi, rev_n=RW.shape[1], rev_warp=RW.mean(),
                                 rev_ctrl=RC.mean(), rev_eff=(RW - RC).mean(), rev_lo=rlo, rev_hi=rhi))
                if inp == "original":
                    lab = d0.loc[dr, "label"].values
                    for g in CL[1:]:
                        k = lab == g
                        glo, ghi = ci((W[:, k] - C[:, k]).mean(0))
                        grades.append(dict(arch=arch, strategy=st, grade=g, n=int(k.sum()),
                                           effect=(W[:, k] - C[:, k]).mean(), lo=glo, hi=ghi))
    return pd.DataFrame(rows), pd.DataFrame(grades)


# ---------------------------------------------------------------- intervention, IDRiD
def intervention_idrid():
    rows = []
    for arch in ("resnet50", "efficientnet_b0"):
        for st in ("frozen", "partial", "full"):
            for inp in ("original", "normalized"):
                ds = [pd.read_csv(V2 / "shortcut_results" / "external" / f"{arch}__{st}__{inp}__seed{s}.csv")
                      for s in SEEDS]
                dr = ds[0].grade.values > 0
                W = np.stack([(d.loc[dr, "pred_crop_to_family"] == 0).values for d in ds]).astype(float)
                C = np.stack([(d.loc[dr, "pred_crop_to_family_ctrl"] == 0).values for d in ds]).astype(float)
                lo, hi = ci((W - C).mean(0))
                rows.append(dict(arch=arch, strategy=st, input=inp, n_dr=W.shape[1], warp=W.mean(), ctrl=C.mean(),
                                 effect=(W - C).mean(), lo=lo, hi=hi))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- transfer strategies
def tl_predictions():
    f = next((TL / "tl_results").glob("test_predictions_*.csv"))
    p = pd.read_csv(f)
    y = p.label.map(CL.index).values
    pred = {c: p[c].map(CL.index).values for c in p.columns if "__seed" in c}
    return y, pred


def qwk(y, p):
    return cohen_kappa_score(y, p, weights="quadratic")


def mf1(y, p):
    return f1_score(y, p, average="macro", labels=range(5), zero_division=0)


def strategy_bootstrap(y, pred):
    pairs = [("full", "partial"), ("full", "frozen"), ("partial", "frozen"), ("full", "scratch"), ("frozen", "scratch")]
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(y), size=(B, len(y)))
    cache = {}

    def scores(arch, st):
        if (arch, st) not in cache:
            P = [pred[f"{arch}__{st}__seed{s}"] for s in SEEDS]
            q = np.array([[qwk(y[i], p[i]) for p in P] for i in idx]).mean(1)
            f = np.array([[mf1(y[i], p[i]) for p in P] for i in idx]).mean(1)
            q0 = np.mean([qwk(y, p) for p in P])
            f0 = np.mean([mf1(y, p) for p in P])
            cache[(arch, st)] = (q0, f0, q, f)
        return cache[(arch, st)]

    rows = []
    for arch in ("resnet50", "efficientnet_b0"):
        for a, b in pairs:
            qa, fa, QA, FA = scores(arch, a)
            qb, fb, QB, FB = scores(arch, b)
            rows.append(dict(arch=arch, diff=f"{a}-{b}", d_qwk=qa - qb, qwk_lo=np.percentile(QA - QB, 2.5),
                             qwk_hi=np.percentile(QA - QB, 97.5), d_f1=fa - fb, f1_lo=np.percentile(FA - FB, 2.5),
                             f1_hi=np.percentile(FA - FB, 97.5)))
    return pd.DataFrame(rows)


def majority(P):
    """Majority vote over seeds; when all three seeds differ, keep the first seed's (42) grade."""
    P = np.stack(P)
    out = P[0].copy()
    for k in range(P.shape[1]):
        v, c = np.unique(P[:, k], return_counts=True)
        if c.max() >= 2:
            out[k] = v[c.argmax()]
    return out


def ensemble_and_deferral(y, pred):
    ens, dfr = [], []
    for arch in ("resnet50", "efficientnet_b0"):
        for st in ("scratch", "frozen", "partial", "full"):
            P = [pred[f"{arch}__{st}__seed{s}"] for s in SEEDS]
            m = majority(P)
            ens.append(dict(arch=arch, strategy=st, qwk_seed=np.mean([qwk(y, p) for p in P]), qwk_ens=qwk(y, m),
                            f1_seed=np.mean([mf1(y, p) for p in P]), f1_ens=mf1(y, m)))
            agree = (P[0] == P[1]) & (P[1] == P[2])
            keep = agree
            dfr.append(dict(arch=arch, strategy=st, agree_share=agree.mean(), deferred=(~agree).sum(),
                            deferred_share=(~agree).mean(),
                            acc_all=np.mean([(p == y).mean() for p in P]),
                            acc_kept=(P[0][keep] == y[keep]).mean(),
                            acc_disagree_per_seed=np.mean([(p[~keep] == y[~keep]).mean() for p in P]),
                            qwk_all=np.mean([qwk(y, p) for p in P]), qwk_kept=qwk(y[keep], P[0][keep])))
    return pd.DataFrame(ens), pd.DataFrame(dfr)


def per_grade(y, pred):
    rows, conf = [], {}
    for arch in ("resnet50", "efficientnet_b0"):
        for st in ("scratch", "frozen", "partial", "full"):
            P = [pred[f"{arch}__{st}__seed{s}"] for s in SEEDS]
            cm = sum(confusion_matrix(y, p, labels=range(5)) for p in P)
            conf[(arch, st)] = cm / cm.sum(1, keepdims=True)
            rec = np.mean([np.diag(confusion_matrix(y, p, labels=range(5))) / np.bincount(y, minlength=5) for p in P], 0)
            far = sum((np.abs(y - p) >= 2).sum() for p in P) / sum((y != p).sum() for p in P)
            rows.append(dict(arch=arch, strategy=st, **{g: r for g, r in zip(CL, rec)}, far_error_share=far))
    return pd.DataFrame(rows), conf


def late_peaks():
    out = {}
    for st in ("scratch", "frozen", "partial", "full"):
        k = 0
        for arch in ("resnet50", "efficientnet_b0"):
            for s in SEEDS:
                h = pd.read_csv(TL / "tl_results" / f"history_{arch}__{st}__seed{s}.csv")
                k += int(h.loc[h.score.idxmax()].epoch) > len(h) - 5
        out[st] = k
    return out


def referral():
    r = pd.read_csv(V2 / "shortcut_results" / "shortcut_results.csv")
    r = r[r.input == "original"]
    cols = ["test_qwk", "test_ref_sens", "test_ref_spec", "test_ref_auc", "test_ece", "ext_crop_qwk",
            "ext_crop_ref_sens", "ext_crop_ref_spec", "ext_crop_ref_auc", "ext_crop_ece", "ext_squash_qwk"]
    return r.groupby(["arch", "strategy"])[cols].mean()


def reliability_data(arch, st):
    """Pooled (confidence, correct) over seeds, APTOS test and IDRiD cropped."""
    ap, ex = [], []
    for s in SEEDS:
        d = pd.read_csv(V2 / "shortcut_results" / "per_image" / f"{arch}__{st}__original__seed{s}.csv")
        P = d[[f"p_{c}" for c in CL]].values
        ap.append((P.max(1), P.argmax(1) == d.label.map(CL.index).values))
        e = pd.read_csv(V2 / "shortcut_results" / "external" / f"{arch}__{st}__original__seed{s}.csv")
        Q = e[[f"p_{c}_crop" for c in CL]].values
        ex.append((Q.max(1), Q.argmax(1) == e.grade.values))
    cat = lambda z: (np.concatenate([a for a, _ in z]), np.concatenate([b for _, b in z]))  # noqa: E731
    return cat(ap), cat(ex)


def figures(conf, dfr):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = HERE / "ieee_tl" / "figures"
    short = ["No DR", "Mild", "Mod.", "Sev.", "PDR"]
    fig, axs = plt.subplots(2, 2, figsize=(3.5, 3.4))
    for ax, (arch, st) in zip(axs.ravel(), [("resnet50", "frozen"), ("resnet50", "full"),
                                            ("efficientnet_b0", "frozen"), ("efficientnet_b0", "full")]):
        m = conf[(arch, st)] * 100
        ax.imshow(m, cmap="Blues", vmin=0, vmax=100)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{m[i, j]:.0f}", ha="center", va="center", fontsize=5,
                        color="white" if m[i, j] > 60 else "black")
        ax.set_xticks(range(5), short, fontsize=5)
        ax.set_yticks(range(5), short, fontsize=5)
        ax.set_title(f"{'ResNet-50' if arch == 'resnet50' else 'EfficientNet-B0'}, {st}", fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "confusion.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for _, r in dfr.iterrows():
        mk = "o" if r.arch == "resnet50" else "s"
        ax.plot([0, r.deferred_share * 100], [r.acc_all, r.acc_kept], marker=mk, lw=0.8, ms=3,
                label=f"{'R-50' if r.arch == 'resnet50' else 'E-B0'} {r.strategy}")
    ax.set_xlabel("Test images deferred (%)", fontsize=6)
    ax.set_ylabel("Accuracy on retained images", fontsize=6)
    ax.tick_params(labelsize=5.5)
    ax.legend(fontsize=4.5, ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "deferral.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.9), sharey=True)
    nb = 10  # display bins; ECE in the table uses 15 bins
    for arch in ("resnet50", "efficientnet_b0"):
        for st in ("frozen", "full"):
            for ax, (c, ok) in zip(axs, reliability_data(arch, st)):
                b = np.minimum((c * nb).astype(int), nb - 1)
                xs = [c[b == i].mean() for i in range(nb) if (b == i).sum() >= 10]
                ys = [ok[b == i].mean() for i in range(nb) if (b == i).sum() >= 10]
                ax.plot(xs, ys, marker="o" if st == "frozen" else "^", ms=2.5, lw=0.8,
                        label=f"{'R-50' if arch == 'resnet50' else 'E-B0'} {st}")
    for ax, t in zip(axs, ("APTOS test", "IDRiD (cropped)")):
        ax.plot([0, 1], [0, 1], color="0.6", lw=0.6, ls="--")
        ax.set_title(t, fontsize=6)
        ax.set_xlabel("Confidence", fontsize=6)
        ax.tick_params(labelsize=5.5)
    axs[0].set_ylabel("Accuracy", fontsize=6)
    axs[1].legend(fontsize=4.5, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "reliability.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    OUT.mkdir(exist_ok=True)
    ap, gr = intervention_aptos()
    ap.to_csv(OUT / "intervention_effects_bootstrap.csv", index=False)
    gr.to_csv(OUT / "intervention_effects_by_grade.csv", index=False)
    print("APTOS intervention (points):\n", (ap.set_index(["arch", "strategy", "input"])[["effect", "lo", "hi", "rev_eff"]] * 100).round(1))
    print("\nBy grade (points):\n", gr.assign(effect=gr.effect * 100, lo=gr.lo * 100, hi=gr.hi * 100).round(1))
    ex = intervention_idrid()
    ex.to_csv(OUT / "idrid_intervention_bootstrap.csv", index=False)
    print("\nIDRiD intervention (points):\n", (ex.set_index(["arch", "strategy", "input"])[["effect", "lo", "hi"]] * 100).round(1))
    for new, old in ((ap, V1 / "intervention_effects_bootstrap.csv"), (ex, V2 / "idrid_intervention_bootstrap.csv")):
        o = pd.read_csv(old)
        gap = max((new.lo - o.lo).abs().max(), (new.hi - o.hi).abs().max()) * 100
        print(f"Against the saved {old.name}: max |effect diff| = {(new.effect - o.effect).abs().max():.1e}, "
              f"max |CI bound diff| = {gap:.2f} points")
    y, pred = tl_predictions()
    sb = strategy_bootstrap(y, pred)
    sb.to_csv(OUT / "strategy_bootstrap.csv", index=False)
    print("\nStrategy bootstrap:\n", sb.round(3))
    en, df = ensemble_and_deferral(y, pred)
    en.to_csv(OUT / "seed_ensemble.csv", index=False)
    df.to_csv(OUT / "seed_deferral.csv", index=False)
    print("\nSeed ensemble:\n", en.round(3))
    print("\nSeed agreement and deferral:\n", df.round(3))
    pg, conf = per_grade(y, pred)
    pg.to_csv(OUT / "per_grade_recall.csv", index=False)
    print("\nPer-grade recall and share of errors >= 2 grades off:\n", pg.round(2))
    print("\nSevere and PDR sent to Moderate, frozen ResNet-50 (%):",
          np.round(conf[("resnet50", "frozen")][[3, 4], 2] * 100, 0))
    print("Runs peaking in their last five epochs (of 6):", late_peaks())
    ref = referral()
    ref.to_csv(OUT / "referral_calibration.csv")
    print("\nReferral and calibration (mean over seeds, original inputs):\n", ref.round(3))
    for arch in ("resnet50", "efficientnet_b0"):
        _, (c, ok) = reliability_data(arch, "full")
        b = np.minimum((c * 10).astype(int), 9)
        print(f"IDRiD accuracy in reliability bins 0.8-0.9 and 0.9-1.0, {arch} full:",
              [round(ok[b == i].mean(), 2) for i in (8, 9)])
    figures(conf, df)
    print("\nFigures written to ieee_tl/figures: confusion.png, deferral.png, reliability.png")


if __name__ == "__main__":
    main()
