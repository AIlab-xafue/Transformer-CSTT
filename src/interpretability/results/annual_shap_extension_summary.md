# Annual SHAP Extension Summary

## Domain-level findings
- `profit`: `1.335247`
- `per_share`: `0.605970`
- `growth`: `0.525091`
- `solvency`: `0.391422`
- `operation`: `0.291574`
- `cashflow`: `0.274615`

## Year-level scale findings
- `2022`: Short `0.1231`, Mid `0.2776`, Long `3.0933`
- `2023`: Short `0.1211`, Mid `0.2779`, Long `2.9613`

## Local case takeaways
- `TP_high_002740_2022` (TP, prob=0.9667): top local feature = `profit__Salnpm` with signed SHAP `0.621206`
- `TP_border_002808_2022` (TP, prob=0.8004): top local feature = `profit__Fiexprt` with signed SHAP `-0.253983`
- `FP_high_300370_2022` (FP, prob=0.9574): top local feature = `profit__Roe_2` with signed SHAP `0.785392`
- `FP_border_000668_2023` (FP, prob=0.8004): top local feature = `profit__Fiexprt` with signed SHAP `0.461983`
- `FN_border_000616_2022` (FN, prob=0.7963): top local feature = `profit__Fiexprt` with signed SHAP `0.601628`
- `FN_low_000989_2023` (FN, prob=0.2379): top local feature = `profit__Salnpm` with signed SHAP `-0.307648`