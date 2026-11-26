# Does Rebalancing Still Help When Duplicates Are Removed? — code, plan and results

Material for the paper *Does Rebalancing Still Help When Duplicates Are Removed? A Controlled Study of Class Imbalance on UNSW-NB15* (X. H. Dang, Q. H. Nguyen, University of Economics Ho Chi Minh City).

## Contents

| Path | What it is |
| --- | --- |
| `notebooks/KLTN_IDS_v3.ipynb` | Notebook used for the reported run (Google Colab, CPU). |
| `notebooks/KLTN_IDS_v3_1.ipynb` | Same design; class weights for XGBoost are computed per training fold during tuning (see the paper, Threats to validity). Not used for the reported numbers. |
| `plan/Ke_hoach_phan_tich_v3.docx` | Pre-specified analysis plan (Vietnamese original, dated 26 Nov 2026, before the full run). |
| `plan/analysis_plan_v3_EN.md` | English translation of the plan. |
| `v3full/` | Outputs of the reported run: `results.csv` (180 runs × 4 test sets), tuned parameters (`params/`), cross-validation scores, class counts before/after each strategy, environment and library versions, true labels, and the data audit (`audit/`: data dictionary, label consistency, label conflicts, removed rows, subset masks). |
| `v2full/results.csv` | Per-run results of the exploratory run (ordinary stratified folds), used for the robustness comparison. |
| `v3_analysis/` | Tables produced by the analysis scripts (hypothesis tests, bootstrap intervals, scenarios A–D, per-class metrics, Pareto front, group bootstrap, class-weight check). |
| `analysis/` | Analysis and figure scripts. Run them from the repository root. |

Per-run predictions and probabilities (`v3full/preds/`, about 190 MB) are archived on Zenodo together with this repository: [Zenodo DOI to be added].

## Data

UNSW-NB15 is not redistributed here. Download `UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv` from https://research.unsw.edu.au/projects/unsw-nb15-dataset (free for academic use; cite the dataset papers).

## Reproducing

1. Open a notebook in Google Colab, put the two CSV files in `MyDrive/KLTN_IDS/data/`, set `QUICK_TEST = False` and run all cells (about 6–8 h).
2. Copy the output folder to `v3full/` and run, from the repository root:
   `python analysis/v3ana.py`, `python analysis/v3boot.py`, `python analysis/v3extra.py <path to UNSW_NB15_testing-set.csv>`, `python analysis/gboot_full.py <testing-set.csv>`, `python analysis/cw_check.py <training-set.csv>`, `python analysis/v3figs2.py`.

Library versions of the reported run are in `v3full/environment.json` (Python 3.13, scikit-learn 1.6.1, imbalanced-learn 0.14.2, XGBoost 3.4.1).
