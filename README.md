# Transformer-CSTT for Corporate Financial Distress Prediction

This repository accompanies *Cross-Scale Temporal Modeling for Corporate Financial Distress Prediction*. It contains the Transformer-CSTT implementation, the six-model comparisons for annual and quarterly financial statements, the frozen data and model weights used for evaluation, and the annual ablation, interpretability, and firm-profile analyses.

**Version 1.1.0** accompanies the revised manuscript. The [analysis guide](analysis/README.md) describes how to reproduce the SHAP values, paired comparisons and 19 updated plots. The source data, trained weights and original experiment code in `data/` and `src/` are unchanged from [v1.0.0](https://github.com/AIlab-xafue/Transformer-CSTT/tree/v1.0.0).

| Manuscript material | File |
| --- | --- |
| Annual and quarterly model comparisons (Tables 3 and 4) | [Metrics, thresholds and counts](analysis/tables/comparison.csv) |
| Paired bootstrap and equal review volumes | [Intervals](analysis/results/paired_intervals.csv) and [case counts](analysis/results/review_volume.csv) |
| Original and independently retrained annual ablations | [PR-AUC and within-run differences](analysis/tables/annual_ablation.csv) |
| SHAP analysis and firm cases | [Global values](analysis/results/features.csv), [case values](analysis/results/case_features.csv) and [window effects](analysis/results/case_windows.csv) |
| Distress status at the input date | [Counts by designation](analysis/results/anchor_status.csv) |
| Manuscript artwork | [Figures 1 through 26](figures/) in SVG format |

The current annual explanations use the same input transformations as the prediction model for both the background sample and the test observations. The SHAP outputs in `src/interpretability/results/` document the earlier analysis of standardized levels. Use [analysis/results/](analysis/results/) to reproduce the manuscript.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/annual/` | Annual model training and six-model evaluation |
| `src/quarterly/` | Quarterly model training, frozen checkpoint evaluation, Figure 4 inference-time ablations, and reference metrics |
| `src/ablation/` | Annual structural ablations, training histories, and plotting code |
| `src/interpretability/` | Model diagnostics, global and local SHAP, and time-scale analysis |
| `src/enterprise_heterogeneity/` | Firm-profile clustering, model comparisons, and case selection |
| `src/enterprise_cases/` | Representative firm cases and financial trajectory plots |
| `data/` | Financial indicator and ST event snapshots, preprocessing code, and frozen model inputs |
| `analysis/` | Manuscript analyses, inputs for paired comparisons and detailed outputs |

## Manuscript figures

The [figures folder](figures/) contains the 26 SVG files embedded in the manuscript. The [original architecture PNG](figures/archive/Figure_01_Transformer_CSTT_Architecture.png) remains available for reference. Additional experiment plots under `src/` reflect the original runs.

Figures 12 and 18 show the same firm-year (002740, 2022). Both use the [same estimate](analysis/results/case_features.csv) and model score of 0.9608. The [display table](figures/figure_12_18_display_values.csv) rounds the score, signed contributions and shares to the precision used in the figures.

## Setup

Use Python 3.10. The evaluation commands were verified on Windows with Python 3.10.19, PyTorch 2.12.1, and XGBoost 3.2.0. Create a virtual environment and install the dependencies.

```bash
python -m venv .venv
# Linux or macOS
source .venv/bin/activate
# Windows PowerShell
# .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The scripts select CPU or CUDA according to their configuration. A CPU can run the evaluations, but training and SHAP attribution can take considerably longer. Use only checkpoints supplied by a trusted source.

## Reproduce the manuscript analyses

Run these commands from the repository root. Use fresh output directories alongside the repository. The supplied checkpoints allow these analyses to run without training.

```bash
python -B analysis/recompute.py . --output ../cstt-rerun
python -B analysis/compare.py --output ../cstt-rerun
python -B analysis/plot.py --results ../cstt-rerun --figures ../cstt-plots
```

To redraw the 19 plots from the included values, run `python -B analysis/plot.py --figures ../cstt-plots`. The [analysis guide](analysis/README.md) gives the sampling design, seeds and result definitions.

## Reproduce the main evaluations

Run the commands from the repository root.

```bash
python data/annual/code/check_dataset.py
python src/annual/eval_main_models_unified.py
python src/quarterly/verify_quarterly_paper_results.py
```

The unified scripts fit Logistic Regression and evaluate the verified XGBoost models and the archived neural network checkpoints. The annual script writes results to `src/annual/outputs/`. The quarterly script writes results to `src/quarterly/outputs/`. Run evaluations in a disposable checkout to preserve the bundled outputs for comparison.

| Dataset | Model | PR-AUC | ROC-AUC | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Annual | Transformer-CSTT | 0.4146 | 0.9199 | 0.2817 | 0.6540 | 0.3938 |
| Quarterly | Transformer-CSTT | 0.4487 | 0.9110 | 0.2415 | 0.8080 | 0.3719 |

The [comparison table](analysis/tables/comparison.csv) reports all six models and their operating thresholds as used in the manuscript. The [annual](src/annual/results/annual_best6_metrics.csv) and [quarterly](src/quarterly/results/quarterly_best6_metrics.csv) summaries under `src/` are archived outputs. The [analysis guide](analysis/README.md) identifies the quarterly LSTM evaluation used in Table 4. Library versions and hardware can affect fitting and retraining.

### XGBoost

The annual and quarterly models under their respective `results/` directories are native XGBoost checkpoints from a verified rerun of the archived training protocol. Each directory contains the training parameters and software versions in `xgboost_verified_config.json` and the validation and test predictions in `xgboost_verified_predictions.csv`. The evaluation commands recompute probabilities and choose thresholds on validation data. They accept `--retrain-xgboost` to fit from the bundled data. The verified rerun used XGBoost 3.2.0 with the estimator's four threads and default OpenMP settings. Overriding OpenMP settings can change the fitted model.

## Original experiments and diagnostics

| Task | Command |
| --- | --- |
| Draw the annual ablation comparison from bundled results | `python src/ablation/code/make_ablation_figure.py` |
| Run the annual ablation training | `python src/ablation/code/run_annual_ablation_search_s04.py --device cpu` |
| Verify all five quarterly ablation results in Figure 4 | `python src/quarterly/eval_quarterly_ablation.py` |
| Evaluate gate and scale diagnostics | `python src/interpretability/run_annual_interpretability.py` |
| Generate the archived firm-profile analysis | `python src/enterprise_heterogeneity/code/build_enterprise_profile_analysis.py` |
| Plot representative firm cases from archived results | `python src/enterprise_cases/code/make_enterprise_case_figures.py` |

The quarterly ablation command evaluates one frozen checkpoint with the correction branch disabled, the gate set to zero or one, or the residual tokens replaced with absolute tokens. The disabled branch and zero gate produce the same long-window baseline. The command writes the measured PR-AUC values and checks them against the [Figure 4 reference](src/quarterly/results/quarterly_ablation_figure4.csv) at four decimal places.

The frozen quarterly checkpoint uses a hidden size of 160 and eight attention heads in each encoder, with semantic decomposition disabled. Both quarterly evaluation commands use this archived configuration.

Some scripts write into their local `results/`, `outputs/`, or `figures/` directories. Use a separate checkout when rerunning experiments. The quarterly CNN and LSTM training entry points are `CNN_single_train.py` and `LSTM_single_train.py`.

See the [dataset guide](data/README.md) for file formats, reconstruction commands, and preprocessing details. The code, data, and reference results accompany the manuscript cited above.

## Version and integrity

The [v1.1.0 tag](https://github.com/AIlab-xafue/Transformer-CSTT/tree/v1.1.0) identifies the snapshot used in the revised manuscript. [SHA256SUMS](SHA256SUMS) records the digest of each file except the manifest itself. In an unmodified copy, run `sha256sum -c SHA256SUMS` from the repository root on systems with GNU coreutils.
