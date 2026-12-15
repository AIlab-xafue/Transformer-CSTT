"""Compute the paired firm bootstrap and fixed-size review comparisons."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

cli=argparse.ArgumentParser()
cli.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[2] / 'cstt-rerun')
dest=cli.parse_args().output
dest.mkdir(exist_ok=True,parents=True)
source=Path(__file__).resolve().parent/'tables'
results=[]
quotas=[]
strata=[]
for freq, comparator, metric, cutoff, budget in [
        ('annual','LSTM','average_precision',0.80,(671,738)),
        ('quarterly','logistic','precision',0.59,(2091,2293))]:
    dat=pd.read_csv(source/f'score_{freq}.csv',dtype={'firm':str},float_precision='round_trip')
    y=dat.outcome.to_numpy(dtype=np.int32)
    group,fi=np.unique(dat.firm,return_inverse=True)
    n=len(group)
    assert dat[['firm','period']].duplicated().sum()==0
    def setup(col,thr):
        score=dat[col].to_numpy()
        if metric=='precision':
            return (fi[(score>=thr)&(y==1)], fi[score>=thr])
        order=np.argsort(-score,kind='stable')
        pos=np.flatnonzero(y[order])
        # Include all observations tied at a given positive's score.
        ends=np.searchsorted(-score[order],-score[order][pos],side='right')-1
        return (order,pos,ends)
    def compute(weight,plan):
        if metric=='precision':
            tp,alerts=plan
            return weight[:,tp].sum(1)/weight[:,alerts].sum(1)
        order,pos,ends=plan
        w=weight[:,fi[order]]
        tp=np.cumsum(w*y[order],axis=1,dtype=np.int32)[:,ends]
        total=np.cumsum(w,axis=1,dtype=np.int32)[:,ends]
        return (w[:,pos]*(tp/np.maximum(1,total))).sum(1)/w[:,pos].sum(1)
    plan1=setup('CSTT',cutoff)
    plan2=setup(comparator,0.65 if freq=='quarterly' else 0.50)
    def difference(w):
        return compute(w,plan1)-compute(w,plan2)
    delta=difference(np.ones((1,n),dtype=np.int32))[0]
    gen=np.random.default_rng(20261215)
    draws=[]
    for _ in range(50):
        weights=np.array([np.bincount(gen.integers(n,size=n),minlength=n) for _ in range(100)],dtype=np.int32)
        draws.extend(difference(weights))
    lower,upper=np.quantile(draws,[.025,.975])
    results.append([freq,n,comparator,metric,delta,lower,upper])
    for model in ('CSTT','single_window'):
        prediction=dat[model].to_numpy()
        order=np.argsort(-prediction,kind='stable')
        for k in budget:
            assert prediction[order[k-1]]>prediction[order[k]]
            quotas.append([freq,model,k,int(y[order[:k]].sum())])
    for st in [0,1]:
        selected=dat.current_designation.to_numpy()==st
        strata.append([freq,st,int(selected.sum()),int(y[selected].sum()),int(y[selected&(dat.CSTT.to_numpy()>=cutoff)].sum())])
for name,rows,columns in [
        ('paired_intervals',results,['frequency','firms','comparator','metric','CSTT_minus_comparator','lower_95','upper_95']),
        ('review_volume',quotas,['frequency','model','alerts','true_positives']),
        ('anchor_status',strata,['frequency','current_designation','observations','positives','true_positives'])]:
    frame=pd.DataFrame(rows,columns=columns)
    frame.to_csv(dest/(name+'.csv'),index=False)
    print(frame.to_string(index=False))
