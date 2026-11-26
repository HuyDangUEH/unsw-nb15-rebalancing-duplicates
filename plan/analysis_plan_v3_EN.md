# Pre-specified analysis plan for the v3 run (English translation)

Original: `Ke_hoach_phan_tich_v3.docx` (Vietnamese), dated 26 November 2026 and saved before notebook v3 was run with `QUICK_TEST = False` (the file's last-modified time is 26 Nov 2026 09:50 +07:00; the full-run results archive was produced at 22:20 the same day). This translation was prepared on 27 November 2026 and adds nothing to the original.

## 1. Purpose and history

The hypotheses and acceptance criteria below are fixed before the v3 run and are not changed after seeing its results. **Transparency:** H1, H2a, H2b, H3 and the thresholds of H1 and H3 were formed after looking at the results of the exploratory v2 run. The v3 run tests them with fixed criteria; v2 is reported as exploratory.

## 2. Main analysis set-up

| Item | Rule |
| --- | --- |
| Main data | Train dedup; test_clean (scenario D). Scenario A (original + full) is the naive reference. |
| Primary metric | Macro-F1 on test_clean, mean over 3 seeds. |
| Secondary metrics | Attack recall, FPR, average precision (binary); macro-recall, per-class recall, attack-level FPR (10-class); weighted-F1, balanced accuracy, precision. |
| Comparisons | Each strategy S1–S4 vs. S0 (same model, data version and task). |
| Intervals | Bootstrap with 1,000 replicates resampling test rows and seeds; the same bootstrap samples for both configurations compared; 95% percentile CI. |
| "Significant" | The 95% CI of the difference excludes 0 AND the difference has the same sign in all 3 seeds. |
| Rare classes | Analysis, Backdoor, Shellcode, Worms. |

## 3. Hypotheses and acceptance criteria (fixed)

| Hypothesis | Statement | Acceptance criterion |
| --- | --- | --- |
| H1 (RQ1) | On original data rebalancing improves binary macro-F1; after deduplication the improvement shrinks markedly. | For both RF and XGB (binary, test_clean): the largest gain over S0 on dedup data < 50% of the largest gain on original data. |
| H2a (RQ2, 10-class) | Rebalancing raises rare-class recall but raises attack-level FPR. | On dedup data, at least 9/12 pairs (model × S1–S4) raise both the mean recall of the 4 rare classes AND the attack-level FPR vs. S0. |
| H2b (RQ2, binary) | Because Normal is the minority class in training, rebalancing lowers FPR and slightly lowers attack recall. | On dedup data, at least 9/12 pairs lower FPR AND do not raise attack recall vs. S0. |
| H3 (RQ3) | The test_full – test_clean gap is mainly due to the class mix, not to easier overlapping rows. | Binary, RF and XGB with S0 and S2, both versions: (a) re-weighting test_full to the Normal share of test_clean reproduces on average ≥ 70% of the macro-F1 drop; AND (b) no configuration in which overlapping rows have both higher recall and lower FPR than non-overlapping rows. |

A hypothesis that misses its criterion is reported as **rejected**; the criterion is not changed.

## 4. Pre-specified descriptive analyses (no acceptance criterion)

- Comparison of scenarios A–D for every configuration.
- Sensitivity to duplicate multiplicity: test_full, test_unique, test_nonoverlap, test_clean.
- Prior-corrected baseline for S0: multiply the odds by the Normal/Attack ratio of the training set (no test labels).
- Per-class recall and confusion matrix of the best 10-class configuration; frequently confused class pairs.
- Pareto front (high attack recall, low FPR) for binary configurations.
- Mean ± SD over 3 seeds for every metric.
- Bootstrap by feature-hash group as a robustness check of the intervals.
- Comparison of v2 (StratifiedKFold) and v3 (StratifiedGroupKFold) as a robustness check.

## 5. Post hoc analyses

Any analysis not listed in Sections 3–4 and proposed after seeing the v3 results is labelled *post hoc* and is not used to accept or reject H1–H3.

## 6. Anticipated exceptions

- If StratifiedGroupKFold cannot split because a rare class has too few groups: increase TUNE_FRACTION equally for all configurations and record it; if it still fails, use StratifiedKFold for that configuration and report it.
- If a run fails: rerun with the same seed; if it fails again, report it as invalid, without substituting another seed.
- The device (GPU/CPU) of every run is recorded in results.csv; a change during the run is reported.
