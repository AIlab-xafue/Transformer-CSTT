# Reproducing the manuscript analyses

These scripts accompany [Transformer-CSTT v1.1.0](https://github.com/AIlab-xafue/Transformer-CSTT/tree/v1.1.0). They read the model, weights and inputs in the same checkout. Run them from the repository root after following the [setup instructions](../README.md#setup).

## Commands

```bash
python -B analysis/recompute.py . --output ../cstt-rerun
python -B analysis/compare.py --output ../cstt-rerun
python -B analysis/plot.py --results ../cstt-rerun --figures ../cstt-plots
```

Use new directories outside the checkout. The three commands evaluate the frozen annual model, compute paired comparisons and draw 19 figures. To draw the same figures directly from the included results, run `python -B analysis/plot.py --figures ../cstt-plots`. Figures 1, 4 to 8 and 16 are supplied as finished artwork. All 26 SVGs appear in [figures](../figures/).

The replay used a CPU with Python 3.10.19, PyTorch 2.12.1+cu126, SHAP 0.49.1, NumPy 2.2.6, pandas 2.3.3, scikit-learn 1.6.1, SciPy 1.13.1 and Matplotlib 3.9.4. The [requirements file](../requirements.txt) lists dependencies. The paths below are relative to this analysis directory.

The [original explanation archive](../src/interpretability/results/annual_shap_values_subset.npz) supplies the indices of the training background and test subset. The model now receives the same transformed inputs for prediction and explanation. Use `results/` for the current values and `../src/interpretability/results/` to inspect the earlier run.

## Annual predictions and explanations

1. The script loads the annual checkpoint cstt_semdecomp_coral05_auto_h05_best.pt and verifies the order of all 36 indicators. It estimates standardization parameters on the training set through 2020. Both the training background and the test observations go through the same input transformation. The short input is the final year-over-year change in the five-year window. The medium input contains a zero vector followed by two first differences. The long input retains five years of levels.
2. The prediction check compares the recomputed scores with the archived scores for 7,113 firm-years in 2022 and 2023. All decisions agree at the 0.80 threshold. There are 671 alerts, 189 true positives and 482 false positives. The archived scores identify the rows and decisions in results/test_scores.csv. The largest score difference and the attribution approximation errors appear in results/checks.json.
3. GradientExplainer estimates contributions to the model logit. The background has 32 positive and 32 negative training observations. The global sample consists of 289 positive and 220 negative test observations. It contains 189 true positives, 100 false negatives, 21 false positives and 199 true negatives. The global computation used seed 42 and 200 draws per observation.
4. Global totals sum the absolute contributions for each observation before taking the sample mean. The mean per cell divides by 36, 108 and 180 for short, medium and long inputs, respectively. See results/features.csv, windows.csv and domains.csv. Domain names follow the financial panel's column prefixes.
5. Each local estimate averages three runs with 1,500 draws per observation and seeds 42, 43 and 44. Signed effects sum across time and windows for each indicator. A window's share equals the absolute value of its signed total divided by the sum of the three absolute window totals. Figures 12 and 18 refer to the same firm-year, 002740 in 2022. The seven firm-years appear in results/case_features.csv and case_windows.csv.
6. In results/attributions.npz, row indices are zero-based within the training or test split. The global array has axes for observation, window position and indicator. The case array adds a leading seed axis. The nine positions are ordered by window length, with one short, three medium and five long positions.

## Model comparisons

- tables/comparison.csv contains the six models at each frequency. The quarterly LSTM row follows the original chart and the independent evaluation with 2,303 alerts (502 true and 1,801 false positives). A separate evaluation record in the original release has 2,304 alerts. Table 4 and Figure 3 use the 2,303-alert evaluation throughout.
- tables/score_annual.csv and score_quarterly.csv contain the ordered firm-period scores used in the paired analyses. Read firm and code as strings to retain leading zeros. The outcome records designation at the next year-end for annual observations and at any of the next four quarter ends for quarterly observations. The field current_designation records ST or *ST at the anchor. Counts by anchor status appear in results/anchor_status.csv.
- results/paired_intervals.csv gives Transformer-CSTT minus the comparator. Each of 5,000 paired bootstrap draws samples firms with replacement and retains all observations of each sampled firm. The generator starts at 20261215 for each frequency. The endpoints are the 2.5th and 97.5th percentiles. Annual average precision compares Transformer-CSTT with LSTM. Quarterly precision compares Transformer-CSTT at 0.59 with logistic regression at 0.65.
- results/review_volume.csv counts true positives among the highest scores at equal review volumes for Transformer-CSTT and the single-window Transformer. The two budgets per frequency correspond to the respective alert counts at the validation thresholds.
- tables/annual_ablation.csv records the original and independent annual evaluations. The latter used the archived protocol on a CPU with seed 42, ten epochs and batches of 512. Each difference compares a variant with the full model in the same run. The independent evaluation was completed separately. The scripts here reuse its recorded results.

## Figures

Figures 2 and 3 use the comparison table. Figures 9 to 14, 18, 20, 22, 24 and 26 use the recalculated attributions. Figure 15 uses tables/profile_summary.csv. The five financial trajectories use tables/annual_case_financial_trajectory.csv. Their dashed lines mark the end of the input period. Later years provide follow-up information. The [figures directory](../figures/) contains the corresponding SVG files.
