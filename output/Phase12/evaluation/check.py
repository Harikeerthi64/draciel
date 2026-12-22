from pathlib import Path
import pandas as pd,numpy as np
from training.evaluate_ml import metrics
base=Path('experiments/phase7')
d=pd.read_csv(base/'predictions.csv',float_precision='round_trip')
m=pd.read_csv(base/'metrics.csv',index_col=0)
assert len(d)==d.utterance_id.nunique()==71237
for name,row in m.iterrows():
    v=metrics(d.target.to_numpy(),*[d[name+'_'+k].to_numpy() for k in ['raw','p','decision']])
    for k,z in row.items(): assert np.isclose(v[k],z,atol=1e-9),(name,k,v[k],z)
    print(name,'OK')
assert (d.review==((d.synthetic_votes!=4*d.stack_decision))).all()
a=d[~d.review]
assert len(a)==48651 and ((a.target!=a.stack_decision)&(a.target==1)).sum()==1168
print('Review counts verified')
