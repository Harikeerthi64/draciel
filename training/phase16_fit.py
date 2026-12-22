"""Fit on physical playback speech, calibrate on two separate hardware pairs."""
import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier
from training.phase16_data import MANIFEST,OUT,MODEL,REV
from backend.detectors.playback import FIELDS,SCHEMA,logits,sha,pool,combine


def verify(records):
    for key in ('sha256','source','uid','speaker','mic'):
        seen={}
        for r in records:
            if seen.setdefault(r[key],r['split'])!=r['split']:
                raise ValueError('Overlapping '+key)
    if len({r['sha256'] for r in records})!=len(records):
        raise ValueError('Duplicate waveform')


def data(split):
    rows=json.loads((OUT/(split+'.json')).read_text())
    valid=[r for r in rows if r['spans']]
    X=np.load(OUT/(split+'.npy'))
    if len(X)!=sum(len(r['spans']) for r in valid):
        raise ValueError('Mismatched feature cache')
    return X,valid,rows


def balanced(rows):
    groups=[(r['uid'],r['language'],r['y']) for r in rows]
    from collections import Counter
    counts=Counter(groups)
    v=np.array([1/counts[k] for k in groups])
    return v/v.sum()


def pooled(rows,scores):
    start=0
    out=[]
    for r in rows:
        end=start+len(r['spans'])
        out.append(pool(scores[start:end],[s[2] for s in r['spans']]))
        start=end
    return np.stack(out)


def train():
    X,rows,_=data('train')
    D,dev,_=data('dev')
    n=np.array([len(r['spans']) for r in rows])
    y=np.repeat([r['y'] for r in rows],n)
    weights=np.repeat(balanced(rows)/n,n)*len(X)
    tree=XGBClassifier(n_estimators=170,max_depth=3,learning_rate=.06,subsample=.8,
                       colsample_bytree=.65,n_jobs=4,random_state=1616)
    tree.fit(X,y,sample_weight=weights)
    scale=StandardScaler().fit(X,sample_weight=weights)
    linear=LogisticRegression(C=.0125,max_iter=1000)
    linear.fit(scale.transform(X),y,sample_weight=weights)
    w=linear.coef_[0]/scale.scale_
    b=float(linear.intercept_[0]-w@scale.mean_)
    Z=pooled(dev,logits(D,tree,w,b))
    labels=np.array([r['y'] for r in dev])
    v=balanced(dev)
    def loss(p):
        z=Z@p[:2]+p[2]
        return v@(np.logaddexp(0,z)-labels*z)+.01*(p@p)
    fit=minimize(loss,np.zeros(3),bounds=[(0,None),(0,None),(None,None)])
    if not fit.success or not any(fit.x[:2]>0):
        raise ValueError('Fusion did not fit')
    MODEL.mkdir(parents=True,exist_ok=True)
    tree.save_model(MODEL/'replay.json')
    np.savez(MODEL/'linear.npz',w=w,b=b)
    cfg=dict(version=16,fields=FIELDS,schema=SCHEMA,weights=fit.x[:2].tolist(),bias=float(fit.x[2]),
             dataset_revision=REV,manifest_sha256=sha(MANIFEST),
             sha256={name:sha(MODEL/name) for name in ('replay.json','linear.npz')})
    (MODEL/'fusion.json').write_text(json.dumps(cfg,indent=2))
    return cfg,tree,w,b


def metrics(rows,field='score'):
    ok=[r for r in rows if field in r]
    y=np.array([r['y'] for r in ok],int)
    s=np.array([r[field] for r in ok])
    pred=s>=.5
    tp=int(sum(pred & (y==1)))
    tn=int(sum(~pred & (y==0)))
    fp=int(sum(pred & (y==0)))
    fn=int(sum(~pred & (y==1)))
    return dict(total=len(rows),scored=len(ok),skipped=len(rows)-len(ok),tp=tp,tn=tn,fp=fp,fn=fn,
                accuracy=(tp+tn)/len(ok) if ok else None,
                balanced_accuracy=(tp/(tp+fn)+tn/(tn+fp))/2 if len(set(y))==2 else None,
                auc=float(roc_auc_score(y,s)) if len(set(y))==2 else None)


def evaluate(cfg,tree,w,b):
    X,valid,rows=data('test')
    scores=logits(X,tree,w,b)
    start=0
    for r in valid:
        spans=[tuple(s) for s in r['spans']]
        windows=[dict(start=a,end=z,speech=n,margins=v.tolist())
                 for (a,z,n),v in zip(spans,scores[start:start+len(spans)])]
        start+=len(windows)
        result=combine(windows,spans,cfg)
        r.update(score=result['score'],prediction=result['prediction'])
        for field,value in result['phase16']['inputs'].items():
            r[field]=float(expit(value))
    report=dict(fusion=metrics(rows),components={k:metrics(rows,k) for k in FIELDS})
    for k in ('language','uid','engine'):
        report[k]={name:metrics([r for r in rows if r[k]==name]) for name in sorted({r[k] for r in rows})}
    for split in ('train','dev','test'):
        _,accepted,all_rows=data(split)
        report[split]=dict(total=len(all_rows),used=len(accepted),human=sum(r['y']==0 for r in accepted),
                           synthetic=sum(r['y']==1 for r in accepted))
    print(report['fusion'],report['components'])
    (OUT/'scores.json').write_text(json.dumps(rows))
    (OUT/'comparison.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    verify(json.loads(MANIFEST.read_text()))
    with threadpool_limits(limits=1):
        evaluate(*train())
