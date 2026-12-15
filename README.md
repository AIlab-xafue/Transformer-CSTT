# Transformer-CSTT for Corporate Financial Distress Prediction

This repository accompanies *Cross-Scale Temporal Modeling for Corporate Financial Distress Prediction*. It contains the Transformer-CSTT implementation, the six-model comparisons for annual and quarterly financial statements, the frozen data and model weights used for evaluation, and the annual ablation, interpretability, and firm-profile analyses.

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

## Manuscript figures

The [figures folder](figures/) contains the 26 figures in manuscript order. Figure 1 uses the original English PNG artwork. Figures 2–26 are the English SVGs embedded in the manuscript. Additional experiment plots are available in the relevant subdirectories of `src/`.

Figures 12 and 18 use the same case result for stock 002740 in anchor year 2022. The [display values](figures/figure_12_18_display_values.csv) record the probability and the SHAP labels as printed in the manuscript figures. The probability of 0.9667 comes from the [selected local cases](src/interpretability/results/annual_shap_selected_cases.csv). The plotted SHAP values were transcribed from the original manuscript figure. The [archived SHAP feature values](src/interpretability/results/annual_shap_local_case_features.csv) and [window values](src/interpretability/results/annual_shap_local_case_scales.csv) are a separate archived result and can differ from the plotted values. For example, the figure labels the net profit margin attribution as 0.636, while the archived feature table records 0.621206. The [firm-profile case table](src/enterprise_cases/data/annual_profile_representative_cases.csv) retains its archived probability of approximately 0.9608 for the same stock and year.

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

These are archived reference values. See [annual metrics](src/annual/results/annual_best6_metrics.csv) and [quarterly metrics](src/quarterly/results/quarterly_best6_metrics.csv) for all six models and their operating thresholds. Library versions and hardware can affect the results of fitting and retraining.

### XGBoost

The annual and quarterly models under their respective `results/` directories are native XGBoost checkpoints from a verified rerun of the archived training protocol. Each directory contains the training parameters and software versions in `xgboost_verified_config.json` and the validation and test predictions in `xgboost_verified_predictions.csv`. The evaluation commands recompute probabilities and choose thresholds on validation data. They accept `--retrain-xgboost` to fit from the bundled data. The verified rerun used XGBoost 3.2.0 with the estimator's four threads and default OpenMP settings. Overriding OpenMP settings can change the fitted model.

## Ablation and interpretation

| Task | Command |
| --- | --- |
| Draw the annual ablation comparison from bundled results | `python src/ablation/code/make_ablation_figure.py` |
| Run the annual ablation training | `python src/ablation/code/run_annual_ablation_search_s04.py --device cpu` |
| Verify all five quarterly ablation results in Figure 4 | `python src/quarterly/eval_quarterly_ablation.py` |
| Evaluate gate and scale diagnostics | `python src/interpretability/run_annual_interpretability.py` |
| Recompute global and local SHAP attributions | `python src/interpretability/run_annual_shap_analysis.py` |
| Extend the SHAP analysis by year and domain | `python src/interpretability/extend_annual_shap_analysis.py` |
| Generate the firm-profile analysis | `python src/enterprise_heterogeneity/code/build_enterprise_profile_analysis.py` |
| Plot representative firm cases from archived results | `python src/enterprise_cases/code/make_enterprise_case_figures.py` |

The quarterly ablation command evaluates one frozen checkpoint with the correction branch disabled, the gate set to zero or one, or the residual tokens replaced with absolute tokens. The disabled branch and zero gate produce the same long-window baseline. The command writes the measured PR-AUC values and checks them against the [Figure 4 reference](src/quarterly/results/quarterly_ablation_figure4.csv) at four decimal places.

The frozen quarterly checkpoint uses a hidden size of 160 and eight attention heads in each encoder, with semantic decomposition disabled. Both quarterly evaluation commands use this archived configuration.

Some scripts write into their local `results/`, `outputs/`, or `figures/` directories. Use a separate checkout when rerunning experiments. The quarterly CNN and LSTM training entry points are `CNN_single_train.py` and `LSTM_single_train.py`.

See the [dataset guide](data/README.md) for file formats, reconstruction commands, and preprocessing details. The code, data, and reference results accompany the manuscript cited above.
