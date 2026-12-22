"""Fit acoustic models on train, then monotone fusion on separate development speakers."""
import hashlib
import json
import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from backend.detectors.paired import DYNAMIC,FIELDS,FEATURE_NAMES,fingerprint,margins
from training.phase15_data import MODEL,OUT


def cohort(name):
    return np.load(OUT/(name+'.npy')),json.loads((OUT/(name+'.json')).read_text())


def check_split(a,b):
    for field in ('speaker','ids'):
        def keys(rows):
            return {(r['domain'],v) for r in rows for v in
                    (r['ids'] if field=='ids' else [r[field]])}
        if keys(a)&keys(b):
            raise ValueError('Split leakage in '+field)


def learn(Z,y):
    mu=Z.mean(axis=0)
    scale=Z.std(axis=0).clip(.01)
    centered=(Z-mu)/scale
    def loss(p):
        z=centered@p[:-1]+p[-1]
        return np.mean(np.logaddexp(0,z)-y*z)+.01*np.sum(p[:-1]**2)
    fit=minimize(loss,np.zeros(Z.shape[1]+1),bounds=[(0,None)]*Z.shape[1]+[(None,None)])
    if not fit.success:
        raise ValueError(fit.message)
    w=fit.x[:-1]/scale
    return w.tolist(),float(fit.x[-1]-mu@w)


def robust_fit(inputs,valid):
    # Fit a shared rule across speaker-balanced domain/channel groups.
    # Penalize very large intercept shifts as well as model weights.
    scale=np.sqrt(np.mean(inputs**2,axis=0)).clip(.01)
    Z=inputs/scale
    y=np.array([r['y'] for r in valid])
    groups={}
    for i,row in enumerate(valid):
        key=(row['domain'],row['play'])
        groups.setdefault(key,{}).setdefault(row['speaker'],[]).append(i)
    weights=[]
    for speakers in groups.values():
        w=np.zeros(len(y))
        for indices in speakers.values():
            w[indices]=1/(len(indices)*len(speakers))
        weights.append(w)
    def objective(p):
        z=Z@p[:-1]+p[-1]
        losses=np.asarray(weights)@(np.logaddexp(0,z)-y*z)
        return np.mean(losses)+.5*np.std(losses)+.01*np.dot(p,p)
    fit=minimize(objective,np.zeros(4),bounds=[(0,None)]*3+[(None,None)])
    if not fit.success:
        raise ValueError(fit.message)
    return (fit.x[:-1]/scale).tolist(),float(fit.x[-1])


def fit(second=False):
    folder=MODEL/'second' if second else MODEL
    folder.mkdir(exist_ok=True,parents=True)
    X,rows=cohort('train')
    T,extra=cohort('tts')
    X=np.vstack((X,T))
    rows+=extra
    if second:
        X=np.vstack((X,np.load(OUT/'second/telugu.npy')))
        rows+=json.loads((OUT/'second/telugu.json').read_text())
    dev,valid=cohort('dev')
    check_split(rows,valid)
    y=np.array([r['y'] for r in rows])
    weights=np.where(y==1,len(y)/(2*y.sum()),len(y)/(2*(1-y).sum()))
    model=XGBClassifier(n_estimators=180,max_depth=3,learning_rate=.06,
                        subsample=.85,colsample_bytree=.65,random_state=1515,n_jobs=3)
    model.fit(X,y,sample_weight=weights)
    model.save_model(folder/'paired.json')
    scale=StandardScaler().fit(X[:,DYNAMIC])
    linear=LogisticRegression(C=.025,max_iter=1000)
    linear.fit(scale.transform(X[:,DYNAMIC]),y,sample_weight=weights)
    coef=linear.coef_[0]/scale.scale_
    bias=float(linear.intercept_[0]-scale.mean_@coef)
    np.savez(folder/'dynamic.npz',coef=coef,bias=bias)
    deep=np.load(OUT/'aasist.npy')
    inputs=margins(dev,deep,model,coef,bias)
    w,b=robust_fit(inputs,valid) if second else learn(inputs,np.array([r['y'] for r in valid]))
    config=dict(version=15,fields=FIELDS,weights=w,bias=b,
                sha256={name:fingerprint(folder/name) for name in ('paired.json','dynamic.npz')},
                feature_names_sha256=hashlib.sha256(json.dumps(FEATURE_NAMES).encode()).hexdigest())
    if second:
        config['revision']=2
    (folder/'fusion.json').write_text(json.dumps(config,indent=2))
    print(config)


if __name__=='__main__':
    import sys
    fit('--second' in sys.argv)
