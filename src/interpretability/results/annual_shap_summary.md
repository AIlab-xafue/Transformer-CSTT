# Annual SHAP Summary

- SHAP method: `shap.GradientExplainer` on model logits.
- Background samples: `64` class-balanced annual training samples.
- Explained samples: `509` test samples (`289` positives, `220` negatives).

## Main findings
- Overall scale importance: Short `0.1221`, Mid `0.2778`, Long `3.0241`.
- Mean cell SHAP: Short `0.0034`, Mid `0.0026`, Long `0.0168`.
- TP scale SHAP: Short `0.1183`, Mid `0.2924`, Long `3.0076`.
- FP scale SHAP: Short `0.1180`, Mid `0.3035`, Long `2.9734`.
- Top global SHAP features:
  - `profit__Roe_2`: `0.353455`
  - `profit__Salnpm`: `0.333401`
  - `profit__Salpm`: `0.229004`
  - `per_share__BscEPS`: `0.224032`
  - `profit__Roa_2`: `0.187461`
  - `profit__Fiexprt`: `0.166479`
  - `growth__BscEPSrt`: `0.135623`
  - `growth__Opncfrt`: `0.123361`
  - `per_share__NasvlBPS`: `0.113002`
  - `solvency__Notie`: `0.112525`
- Long-window position importance peaks at: `t-4=0.0085`, `t-3=0.0084`, `t0=0.0347`.