"""Figures from the acquisition-shortcut run (shortcut_download_v1) and the images.

  geometry_scatter.png      retina bounding-box width vs height for every deduplicated image
  intervention_example.png  one non-family DR test image: as is / control / warped to the family box,
                            and one family No DR test image (examples chosen by a fixed rule: first by name)
  intervention_effects.png  warp-minus-control effect with 95% image-level bootstrap intervals

Usage: python make_tl_paper_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import binary_fill_holes, label

HERE = Path(__file__).resolve().parent
RES = HERE / "shortcut_download_v1" / "shortcut_results"
IMG_ROOT = HERE / "dr_dataset_224_2019" / "colored_images"
OUT = HERE / "ieee_tl" / "figures"
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK_2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
FAMILY_WH = (150, 201)
plt.rcParams.update({"font.size": 6.5, "axes.edgecolor": AXIS, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelcolor": INK_2, "text.color": INK})


def retina_mask(rgb):
    lab, n = label(rgb.max(axis=2) > 15)
    if n == 0:
        return np.zeros(rgb.shape[:2], dtype=bool)
    return binary_fill_holes(lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1)


def bbox(m):
    ys, xs = np.where(m)
    return ys.min(), ys.max() + 1, xs.min(), xs.max() + 1


def rs(a, wh):
    return np.asarray(Image.fromarray(np.ascontiguousarray(a)).resize(wh, Image.BILINEAR))


def warp(rgb):
    y0, y1, x0, x1 = bbox(retina_mask(rgb))
    out = np.zeros_like(rgb)
    w, h = FAMILY_WH
    oy, ox = (224 - h) // 2, (224 - w) // 2
    out[oy:oy + h, ox:ox + w] = rs(rgb[y0:y1, x0:x1], FAMILY_WH)
    return out


def control(rgb):
    y0, y1, x0, x1 = bbox(retina_mask(rgb))
    out = rgb.copy()
    out[y0:y1, x0:x1] = rs(rs(rgb[y0:y1, x0:x1], FAMILY_WH), (x1 - x0, y1 - y0))
    return out


def load(row):
    return np.asarray(Image.open(IMG_ROOT / row.label / row.image).convert("RGB").resize((224, 224)))


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=2)


def geometry_scatter(geo):
    hw = []
    for r in geo.itertuples():
        y0, y1, x0, x1 = bbox(retina_mask(load(r)))
        hw.append(((y1 - y0) / 224, (x1 - x0) / 224))
    geo[["h", "w"]] = np.array(hw)
    geo.to_csv(RES.parent / "image_bbox_geometry.csv", index=False)
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(3.45, 2.05))
    for nodr, color, name in [(True, BLUE, "No DR"), (False, ORANGE, "DR (any grade)")]:
        d = geo[(geo.label == "No_DR") == nodr]
        ax.scatter(d.w + rng.normal(0, 0.003, len(d)), d.h + rng.normal(0, 0.003, len(d)), s=2.2, color=color,
                   alpha=0.45, linewidths=0, label=f"{name} (n={len(d):,})", zorder=2)
    fam = geo[geo.family]
    ax.annotate(f"elliptical family\n{len(fam)} images, {(fam.label == 'No_DR').mean():.0%} No DR",
                xy=(0.672, 0.897), xytext=(0.715, 0.915), fontsize=6, color=INK_2,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    ax.set_xlabel("Retina bounding-box width (fraction of frame)")
    ax.set_ylabel("Height (fraction of frame)")
    ax.grid(color=GRID, linewidth=0.5, zorder=0)
    style(ax)
    ax.legend(loc="lower right", frameon=False, fontsize=6, markerscale=3, handletextpad=0.2)
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / "geometry_scatter.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return geo


def intervention_example(geo):
    test = geo[geo.split == "test"].sort_values("image")
    dr = test[(test.label != "No_DR") & ~test.family].iloc[0]
    fam = test[(test.label == "No_DR") & test.family].iloc[0]
    x = load(dr)
    panels = [(x, f"DR ({dr.label.replace('_', ' ')})\nas acquired"), (control(x), "control:\nsame resampling"),
              (warp(x), "warped to the\nfamily's box"), (load(fam), "family image\n(No DR), as acquired")]
    fig, axes = plt.subplots(1, 4, figsize=(3.45, 1.15))
    for ax, (im, title) in zip(axes, panels):
        ax.imshow(im)
        ax.set_title(title, fontsize=5.8, color=INK_2, pad=2)
        ax.axis("off")
    fig.tight_layout(pad=0.15, w_pad=0.3)
    fig.savefig(OUT / "intervention_example.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("Examples:", dr.image, dr.label, "|", fam.image)


def intervention_effects():
    e = pd.read_csv(RES.parent / "intervention_effects_bootstrap.csv")
    order = [("resnet50", "frozen"), ("resnet50", "partial"), ("resnet50", "full"),
             ("efficientnet_b0", "frozen"), ("efficientnet_b0", "partial"), ("efficientnet_b0", "full")]
    names = {"resnet50": "ResNet-50", "efficientnet_b0": "EfficientNet-B0"}
    fig, ax = plt.subplots(figsize=(3.45, 1.95))
    y = np.arange(len(order))
    for off, inp, color, lab in [(-0.15, "original", ORANGE, "as acquired"), (0.15, "normalized", BLUE, "geometry-normalized")]:
        d = e[e.input == inp].set_index(["arch", "strategy"]).loc[order]
        ax.errorbar(d.effect, y + off, xerr=[d.effect - d.lo, d.hi - d.effect], fmt="o", ms=3, color=color,
                    ecolor=color, elinewidth=0.9, capsize=0, label=lab, zorder=3)
    ax.axvline(0, color=AXIS, lw=0.8, zorder=1)
    ax.set_yticks(y, [f"{names[a]}, {s}" for a, s in order], color=INK)
    ax.invert_yaxis()
    ax.set_xlabel("Change in share of DR images called No DR\n(warped to family box minus control)")
    ax.grid(axis="x", color=GRID, linewidth=0.5, zorder=0)
    style(ax)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.legend(loc="lower right", frameon=False, fontsize=6, handletextpad=0.2)
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / "intervention_effects.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    geo = pd.read_csv(RES / "image_geometry.csv")
    geo = geometry_scatter(geo)
    intervention_example(geo)
    intervention_effects()
    print("Saved figures to", OUT)
