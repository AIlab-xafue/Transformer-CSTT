"""Reproduce the annual SHAP analysis with the fixed annual Transformer-CSTT checkpoint.

Usage: python -B analysis/recompute.py . --output ../cstt-rerun
This program reads the repository but never writes to its data or code directories.
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import shap
import torch
from sklearn.metrics import average_precision_score

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('repository', type=Path, nargs='?', default=Path(__file__).resolve().parents[1])
parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[2] / 'cstt-rerun')
args = parser.parse_args()
repo, out = args.repository.resolve(), args.output.resolve()
if out == repo or repo in out.parents:
    raise ValueError('Choose an output directory outside the original repository.')
out.mkdir(parents=True, exist_ok=True)
sys.dont_write_bytecode = True
sys.path.insert(0, str(repo / 'src' / 'annual'))
import Transformer_135y as net

torch.set_num_threads(4)
torch.manual_seed(42)
np.random.seed(42)
annual = repo / 'data/annual/processed'
model_file = annual / 'cstt_semdecomp_coral05_auto_h05_best.pt'
state = torch.load(model_file, map_location='cpu', weights_only=True)
model = net.CSTT_5ySampleGate(in_dim=net.IN_DIM, d_model=net.D_MODEL)
model.load_state_dict(state.get('model',state), strict=True)
model.eval()
assert net.USE_SEMANTIC_DECOMP and net.TREND_MODE == 'delta' and net.SHOCK_SOURCE == 'x5_delta_last'
data = np.load(annual / 'dataset_windows.npz', allow_pickle=False)
meta = pd.read_csv(annual / 'meta.csv', dtype={'code': str})
meta['code'] = meta.code.str.zfill(6)
years = meta.anchor_year.to_numpy()
train, test = years <= 2020, years >= 2022
df = meta.loc[test, ['code','anchor_year']].reset_index(drop=True)
y = data['y'].reshape(-1).astype(int)
assert len(df) == 7113 and y[test].sum() == 289 and not df.duplicated().any()
names = list(pd.read_csv(annual / 'panel_annual.csv', nrows=0).columns[2:38])
assert all('__' in n for n in names) and len(set(names)) == 36
# Verify field order with the latest row of each annual window.
panel = pd.read_csv(annual / 'panel_annual.csv', dtype={'code':str}, usecols=['code','year']+names)
panel['code'] = panel.code.str.zfill(6)
last = panel.set_index(['code','year']).loc[list(zip(df.code, df.anchor_year)), names]
np.testing.assert_allclose(last.to_numpy(dtype=np.float32), data['Xl'][test,-1,:], rtol=1e-5,atol=1e-6)

# Only reuse row indices from the original explanation sample.
idx = np.load(repo / 'src/interpretability/results/annual_shap_values_subset.npz',allow_pickle=False)
bi, ei = idx['bg_idx'].astype(int), idx['exp_idx'].astype(int)
assert len(bi)==64 and y[train][bi].sum()==32
assert len(np.unique(ei))==509 and y[test][ei].sum()==289
bg0, test0 = [], []
for key in ('Xs','Xm','Xl'):
    arr = data[key]
    tr, _, te = net.standardize_train_only(arr[train],arr[train][:1],arr[test])
    bg0.append(torch.tensor(tr[bi], dtype=torch.float32))
    test0.append(torch.tensor(te, dtype=torch.float32))
# Use exactly the same semantic transformation for the training background
# and the test windows. Attributions refer to the three encoder inputs.
bg = list(net.semantic_decompose(*bg0))
xs = list(net.semantic_decompose(*test0))
class Logit(torch.nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core
    def forward(self, short, medium, long):
        return self.core(short,medium,long)[0].reshape(-1,1)

wrapped = Logit(model).eval()
with torch.no_grad():
    background_logit = float(wrapped(*bg).mean())
    logits = torch.cat([wrapped(*[x[i:i+512] for x in xs]) for i in range(0,len(df),512)]).view(-1)
    p = torch.sigmoid(logits).numpy()
ref = np.load(repo / 'src/enterprise_heterogeneity/score_outputs/Transformer-135y.npz', allow_pickle=False)
scores = ref['test_prob'].reshape(-1)
assert np.array_equal(ref['y_test'].reshape(-1), y[test])
assert np.array_equal(p >= 0.80, scores >= 0.80)
assert np.max(abs(scores-p)) < 1e-5
df['outcome'],df['score'] = y[test],scores
df['prediction'] = (scores>=0.80).astype(int)
df['group'] = np.where(df.prediction==1,np.where(df.outcome==1,'TP','FP'),np.where(df.outcome==1,'FN','TN'))
df['in_global_subset'] = np.isin(np.arange(len(df)),ei)
df.to_csv(out/'test_scores.csv',index=False)
summary = dict(test_records=len(df), precision_threshold=0.80, alerts=int(df.prediction.sum()),
               true_positives=int((df.group=='TP').sum()),false_positives=int((df.group=='FP').sum()),
               average_precision=float(average_precision_score(y[test],scores)),
               largest_prediction_difference=float(abs(scores-p).max()), changed_decisions=int(((p>=.8)!=(scores>=.8)).sum()),
               background_logit=background_logit, group_counts=df.iloc[ei].group.value_counts().to_dict(),
               numpy=np.__version__,pandas=pd.__version__,shap=shap.__version__,torch=str(torch.__version__))
print('Validated',summary,flush=True)
np.random.seed(42)
torch.manual_seed(42)
explainer = shap.GradientExplainer(wrapped,bg)
def explain(index, nsamples, seed=None):
    raw = explainer.shap_values([x[index] for x in xs],nsamples=nsamples,rseed=seed)
    ans = np.concatenate([v.reshape(len(index),steps,36) for v,steps in zip(raw,(1,3,5))],axis=1)
    assert np.isfinite(ans).all() and ans.shape==(len(index),9,36)
    return ans

global_sv = explain(ei,200)
global_abs = np.abs(global_sv)
names_by_domain = np.array([name.split('__')[0] for name in names])
scales = {'Short':slice(0,1),'Medium':slice(1,4),'Long':slice(4,9)}
total = global_abs.sum(axis=1)
pd.DataFrame(dict(feature=names,mean_abs_sum=total.mean(axis=0),**{s:global_abs[:,sl,:].sum(axis=1).mean(axis=0) for s,sl in scales.items()})).sort_values('mean_abs_sum',ascending=False).to_csv(out/'features.csv',index=False)
breaks={'All':np.ones(len(ei),bool)}
for year in (2022,2023):
    breaks[str(year)] = df.iloc[ei].anchor_year.to_numpy()==year
for group in ('TP','FP','FN','TN'):
    breaks[group]=df.iloc[ei].group.to_numpy()==group
rows, domains=[],[]
for group,b in breaks.items():
    for s,sl in scales.items():
        vals=global_abs[b,sl,:]
        rows.append([group,int(b.sum()),s,vals.sum(axis=(1,2)).mean(),vals.mean()])
    for d in sorted(set(names_by_domain)):
        domains.append([group,int(b.sum()),d,total[b][:,names_by_domain==d].sum(axis=1).mean()])
pd.DataFrame(rows,columns=['group','n','window','mean_total_abs','mean_cell_abs']).to_csv(out/'windows.csv',index=False)
pd.DataFrame(domains,columns=['group','n','domain','mean_total_abs']).to_csv(out/'domains.csv',index=False)
print('Global',rows[:3],domains[:6],flush=True)
cases=[('002740',2022),('300370',2022),('000616',2022),('300029',2022),('002951',2023),('002485',2023),('600185',2023)]
keys=list(zip(df.code,df.anchor_year))
ci=np.array([keys.index(k) for k in cases])
repeats=[]
for seed in (42,43,44):
    np.random.seed(seed)
    torch.manual_seed(seed)
    repeats.append(explain(ci,1500,seed))
case_sv=np.stack(repeats)
local=case_sv.mean(0)
means=local.sum(1)
details,window_rows=[],[]
for i,case in enumerate(cases):
    meta_row=[*case,df.group.iloc[ci[i]],scores[ci[i]]]
    for j in np.argsort(-np.abs(means[i])):
        details.append([*meta_row,names[j],means[i,j]])
    net_effects=[local[i,sl,:].sum() for sl in scales.values()]
    denom=sum(abs(x) for x in net_effects)
    for s,value in zip(scales,net_effects):
        window_rows.append([*meta_row,s,value,abs(value)/denom])
fields=['code','anchor_year','group','score']
pd.DataFrame(details,columns=fields+['feature','signed_effect']).to_csv(out/'case_features.csv',index=False)
pd.DataFrame(window_rows,columns=fields+['window','signed_effect','share_of_absolute_window_totals']).to_csv(out/'case_windows.csv',index=False)
summary['case_additivity_residuals'] = dict(zip([u[0] for u in cases],(logits.numpy()[ci]-background_logit-means.sum(1)).tolist()))
summary['global_median_abs_residual']=float(np.median(np.abs(logits.numpy()[ei]-background_logit-global_sv.sum((1,2)))))
np.savez_compressed(out/'attributions.npz',feature_names=np.array(names),background_rows=bi,global_test_rows=ei,global_shap=global_sv,case_test_rows=ci,case_shap_by_seed=case_sv,seeds=np.array([42,43,44]))
(out/'checks.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print('Completed',summary['case_additivity_residuals'],flush=True)
