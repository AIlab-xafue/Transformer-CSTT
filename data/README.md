# Financial Distress Datasets

The annual and quarterly experiments use structured financial indicators for listed companies and Special Treatment (ST) events as a proxy for distress. Stock codes identify the company across input tables. Read stock codes as strings to retain leading zeros.

## Data layout

| File or directory | Contents |
| --- | --- |
| `raw_data/{solvency,growth,operation,per_share,cashflow,profit}_{1,2}.csv` | Six groups of financial indicators, each split into two source shards |
| `raw_data/st_events.csv` | Stock code, announcement date, effective date, and ST event category |
| `raw_data/field_dictionary.csv` | English definitions keyed by group and source column |
| `annual/processed/panel_annual.csv` | Annual feature panel and labels |
| `quarterly/processed/panel_with_labels.csv` | Quarterly feature panel and labels |
| `{annual,quarterly}/processed/meta.csv` | Row-aligned stock codes and anchor dates or periods |
| `{annual,quarterly}/processed/dataset_windows.npz` | Feature windows `Xs`, `Xm`, and `Xl`, labels `y`, and feature metadata |
| `{annual,quarterly}/processed/*.pt` | Frozen model weights used by evaluation scripts |

Financial CSVs retain the original machine-readable column names and carry English descriptions on row two. The ST event table carries the same type of descriptive row. Its event descriptions were translated in step with both preprocessors. Two original company-name columns were omitted because the model inputs and labels are keyed by stock code.

The supplied processed arrays use 36 financial indicators. Annual input windows span 1, 3, and 5 years. Quarterly input windows span 4, 12, and 20 quarters. The evaluation scripts use samples through 2020 for training, 2021 for validation, and 2022 onward for the test split.

## Rebuild the data

Run from the repository root in a disposable checkout. These commands write new panels, metadata, and windows into the corresponding `processed/` directories.

```bash
python data/annual/code/make_dataset_v2.py
python data/quarterly/code/make_dataset.py
```

The reconstruction commands reproduce the feature arrays, labels, and per-sample metadata in the frozen snapshots. The archived annual panel also includes 36 observation-indicator columns that are absent from the reconstructed panel and unused in the model arrays.

The archived panel builder computes imputation and outlier clipping before the time split. Consequently, reconstructing the archived inputs uses distributional information from later rows. Model standardization, model selection, and threshold selection in the main evaluations follow the documented training and validation splits. Use the bundled snapshots to reproduce the reported results under this archived preprocessing protocol.
