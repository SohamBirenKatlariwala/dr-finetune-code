# How Much to Fine-Tune? Transfer Depth and Shortcut Use in Diabetic Retinopathy Grading

Code and result tables for the paper of the same title. The study does two things:
- It compares training from scratch, a frozen backbone, partial fine-tuning (last stage) and full fine-tuning for
  ResNet-50 and EfficientNet-B0, over three seeds, on a deduplicated APTOS split (2,473 / 530 / 531 images).
- It tests whether the networks use the photographs' acquisition geometry (the width of the retina in the frame)
  as a shortcut. The test is a controlled warp intervention, run on APTOS and on external IDRiD images.

## Contents
| Path | What it is |
|---|---|
| `notebooks/Transfer_Learning_Strategies_DR.ipynb` | Transfer-depth experiment (Kaggle, GPU T4; 24 runs, seeds 42-44) |
| `notebooks/Acquisition_Shortcut_DR.ipynb` | Shortcut experiment: framing probes, silhouette-only model, warp intervention with matched controls, geometry normalization, IDRiD replication |
| `tl_results_download/tl_results/` | Transfer-depth output: `tl_results.csv` (Table I, trainable-parameter counts), `history_*.csv`, `test_predictions_*.csv` |
| `shortcut_download_v1/` | Shortcut run on APTOS (39 runs): `shortcut_results/` (framing_probes.csv, shortcut_results.csv, per_image/), `intervention_effects_bootstrap.csv`, `image_bbox_geometry.csv` |
| `shortcut_download_v2/` | Second shortcut run, which adds the IDRiD replication. It reproduces version 1 exactly on every APTOS number. Contains `shortcut_results/external/` and `idrid_intervention_bootstrap.csv`. |
| `make_tl_paper_figures.py` | Draws `geometry_scatter.png`, `intervention_example.png`, `intervention_effects.png`. The example figure needs the APTOS images. |
| `make_tl_page_fill_v2.py` | Seed agreement (Fleiss' kappa) and `seed_agreement.png`; writes `tl_results_download/tl_extra_numbers.json` |
| `make_page_fill_figures.py` | Draws `strategy_curves.png` and prints per-grade recall by transfer strategy |
| `make_analyses.py` | Everything else computed from the saved predictions: intervention effects and their bootstrap intervals (APTOS, by grade, IDRiD), paired strategy bootstrap, seed ensemble, seed agreement and deferral, per-grade recall, confusion shares, late-peaking runs, referral and calibration table. Writes `analysis_outputs/*.csv` and `confusion.png`, `deferral.png`, `reliability.png` |
| `leakage_audit.py`, `leakage_audit/` | Split and duplicate audit; output tables included |
| `ieee_tl/figures/` | Where the scripts write the figures |

## Data (not included)
The fundus images are not redistributed here. Download them from Kaggle:
- APTOS 2019, 224 x 224 version: `sovitrath/diabetic-retinopathy-224x224-2019-data`
- IDRiD (external test, shortcut notebook only): `aaryapatel98/indian-diabetic-retinopathy-image-dataset`

The notebooks read the data from `/kaggle/input/` and assert the split sizes. For the scripts that need the images
locally, put the APTOS images in `dr_dataset_224_2019/colored_images/<grade>/<image>.png`.

## Reproduce
1. Run the two notebooks on Kaggle with a GPU and the datasets attached. Download their outputs into
   `tl_results_download/tl_results/` and `shortcut_download_v2/shortcut_results/`. The tables from our runs are
   already included, so you can skip this step.
2. `pip install -r requirements.txt`
3. Recompute:
   ```
   python make_tl_page_fill_v2.py
   python make_page_fill_figures.py
   python make_tl_paper_figures.py
   python make_analyses.py
   ```
   `make_tl_paper_figures.py` needs the APTOS images for `intervention_example.png`. The others need only the
   saved tables. `make_analyses.py` takes a few minutes (the paired bootstrap re-scores 2,000 resamples).

## What reproduces exactly, and what does not
- Every point estimate in the paper (QWK, macro-F1, recall, intervention effects, ensemble, deferral, referral,
  calibration) is recomputed exactly from the saved predictions.
- Bootstrap intervals use 2,000 image-level resamples with `numpy.random.default_rng(0)`. The interval tables
  saved with the original runs (`shortcut_download_v1/intervention_effects_bootstrap.csv`,
  `shortcut_download_v2/idrid_intervention_bootstrap.csv`) come from an earlier run of the bootstrap whose
  random draws were not recorded. They are kept unchanged. `make_analyses.py` prints the largest gap
  between them and its recomputed intervals: 0.13 points (APTOS) and 0.19 points (IDRiD), which is one or two
  resampling steps of 1/n. The paired strategy bootstrap (`analysis_outputs/strategy_bootstrap.csv`) shares
  one resample index across strategies; its bounds can differ from the printed table by up to 0.005.
- Majority vote over seeds: when all three seeds disagree, the seed-42 grade is kept.
- The reliability figure uses 10 equal-width bins and drops bins with fewer than 10 images. The ECE values in
  the referral table use 15 bins and come from the notebook (`shortcut_results.csv`).
- `image_bbox_geometry.csv` (retina bounding box per image) is rewritten by `make_tl_paper_figures.py` from the
  APTOS images; with the images in place it regenerates identically.
- `dataset_examples.png`, `example_errors.png` and the two diagrams in the paper are illustrations made from
  individual images and are not generated here.

The fully fine-tuned and frozen configurations were run in both notebooks as independent repeats. They gave
identical test QWK in all 18 matched runs.
