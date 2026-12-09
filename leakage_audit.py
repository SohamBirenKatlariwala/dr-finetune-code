"""Near-duplicate leakage audit across the train/validation/test split used by every experiment.

Raw pixel correlation does not discriminate fundus photographs (every image is a bright disc on
black, so unrelated images correlate at about 0.99). Each image is therefore reduced to a
vessel-pattern fingerprint: the green channel at 128x128, high-pass filtered (minus a Gaussian blur,
sigma 3) so only fine structure such as vessels remains, restricted to the retina, and z-scored.
All image pairs are compared by Pearson correlation, both as stored and after a horizontal flip, a
vertical flip and a 180-degree rotation (so mirrored copies are also caught). Pairs above THRESHOLD
are reported with their split and label, and the highest cross-split pairs are rendered for visual
confirmation.

Outputs (leakage_audit/): near_duplicate_pairs.csv, top_cross_split_pairs.png, summary printed.
Usage: python leakage_audit.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE / "dr_dataset_224_2019" / "colored_images"
OUT = HERE / "leakage_audit"
THRESHOLD = 0.90
SIDE = 128


def fingerprint(rgb):
    from scipy.ndimage import binary_erosion, gaussian_filter
    g = np.asarray(Image.fromarray(rgb).resize((SIDE, SIDE), Image.BILINEAR)).astype(np.float32)
    mask = binary_erosion(g.max(axis=2) > 15, iterations=4)  # retina only, away from its rim
    hp = g[:, :, 1] - gaussian_filter(g[:, :, 1], 3)
    hp[~mask] = 0
    return hp


def vec(a):
    a = a.ravel()
    return (a - a.mean()) / (a.std() + 1e-6) / np.sqrt(a.size)


def main():
    df = pd.read_csv(OUT / "split_hashes.csv")
    imgs = np.stack([fingerprint(np.asarray(Image.open(ROOT / r.label / f"{r.image}.png").convert("RGB")))
                     for r in df.itertuples()])
    base = np.stack([vec(x) for x in imgs])
    variants = {"as stored": base,
                "horizontal flip": np.stack([vec(x[:, ::-1]) for x in imgs]),
                "vertical flip": np.stack([vec(x[::-1, :]) for x in imgs]),
                "rotated 180": np.stack([vec(x[::-1, ::-1]) for x in imgs])}
    best = np.full((len(df), len(df)), -1.0, dtype=np.float32)
    how = np.zeros((len(df), len(df)), dtype=np.int8)
    for k, (name, v) in enumerate(variants.items()):
        c = base @ v.T
        c = np.maximum(c, c.T)  # symmetric: compare i-transformed-j and j-transformed-i
        upd = c > best
        best[upd], how[upd] = c[upd], k
    np.fill_diagonal(best, -1)
    iu = np.triu_indices(len(df), 1)
    corr = best[iu]
    print("pairs compared:", corr.size)
    for q in [0.999, 0.9999]:
        print(f"  {q:.2%} quantile of best correlation: {np.quantile(corr, q):.3f}")
    sel = np.where(corr > THRESHOLD)[0]
    names = list(variants)
    rows = []
    for s in sel:
        i, j = iu[0][s], iu[1][s]
        rows.append({"image_a": df.image[i], "label_a": df.label[i], "split_a": df.split[i],
                     "image_b": df.image[j], "label_b": df.label[j], "split_b": df.split[j],
                     "corr": float(corr[s]), "match": names[how[i, j]]})
    pairs = pd.DataFrame(rows).sort_values("corr", ascending=False)
    pairs["cross_split"] = pairs.split_a != pairs.split_b
    pairs["label_conflict"] = pairs.label_a != pairs.label_b
    pairs.to_csv(OUT / "near_duplicate_pairs.csv", index=False)
    print(f"pairs above {THRESHOLD}: {len(pairs)} | cross-split: {pairs.cross_split.sum()} | "
          f"label conflict: {pairs.label_conflict.sum()} | by match type: {pairs.match.value_counts().to_dict()}")
    hist = np.histogram(corr, bins=[-1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.01])
    print("pair count by correlation band:", dict(zip([f"{b:.2f}" for b in hist[1][:-1]], hist[0].tolist())))
    print(pairs.head(40).to_string(index=False))

    # Highest cross-split pairs regardless of threshold, for visual confirmation of where the line lies
    cross = np.array([df.split[a] != df.split[b] for a, b in zip(*iu)])
    order = np.argsort(-np.where(cross, corr, -1))[:8]
    fig, axes = plt.subplots(2, 8, figsize=(16, 4.4))
    for col, s in enumerate(order):
        i, j = iu[0][s], iu[1][s]
        for row, k in enumerate((i, j)):
            ax = axes[row, col]
            ax.imshow(Image.open(ROOT / df.label[k] / f"{df.image[k]}.png").convert("RGB"))
            ax.set_title(f"{df.split[k]} {df.label[k][:8]}" + (f"\nr={corr[s]:.4f}" if row == 0 else ""), fontsize=7)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "top_cross_split_pairs.png", dpi=70)
    print("Top-8 cross-split correlations:", np.round(corr[order], 4).tolist())


if __name__ == "__main__":
    main()
