"""Train a channel classifier using only recording conditions as targets."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import numpy as np
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier
from backend.features import extract_features
from backend.preprocessing import prepare_audio
from backend.detectors.telephone import bandwidth
from backend.detectors.playback import sha,SCHEMA
from training.phase16_data import DATA,ROOT

OUT=ROOT/'experiments/phase17'
MODEL=ROOT/'models/phase17'


def physical(row):
    a=prepare_audio(DATA/'audio'/(row['sha256']+'.wav'))
    return extract_features(a.samples),bandwidth(a.samples)


def build():
    OUT.mkdir(exist_ok=True)
    MODEL.mkdir(exist_ok=True)
    for split in ('train','dev','test'):
        rows=json.loads((ROOT/'experiments/phase16'/(split+'.json')).read_text())
        rows=[r for r in rows if r['spans']]
        with threadpool_limits(limits=1),ThreadPoolExecutor(4) as pool:
            features,bands=zip(*pool.map(physical,rows))
        np.save(OUT/(split+'.npy'),np.stack(features))
        (OUT/(split+'.json')).write_text(json.dumps([dict(sha256=r['sha256'],y=r['y'],uid=r['uid'],
            seconds=r['seconds'],band=b) for r,b in zip(rows,bands)]))
        print(split,len(rows),flush=True)


def fit():
    p=ROOT/'experiments/phase15'
    X=np.load(p/'train.npy')
    y=np.array([r['play'] for r in json.loads((p/'train.json').read_text())],int)
    # Include direct short speech to reduce dependence on clip length.
    cache=np.load(ROOT/'experiments/phase13/acoustic.npz')
    raw=cache['x'][cache['mask']][::3]
    physical=np.load(OUT/'train.npy')
    data=np.vstack([X,raw,physical])
    labels=np.r_[y,np.zeros(len(raw)),np.ones(len(physical))]
    weights=np.where(labels==1,len(data)/(2*labels.sum()),len(data)/(2*(1-labels).sum()))
    m=XGBClassifier(n_jobs=3,max_depth=4,n_estimators=160,learning_rate=.06,
                    colsample_bytree=.75,subsample=.85,random_state=1717)
    m.fit(data,labels,sample_weight=weights)
    m.save_model(MODEL/'environment.json')
    dev=np.load(p/'dev.npy')
    direct=dev[[not r['play'] for r in json.loads((p/'dev.json').read_text())]]
    neg=m.predict_proba(direct)[:,1]
    pos=m.predict_proba(np.load(OUT/'dev.npy'))[:,1]
    cuts=np.arange(50,96)/100
    cutoff=float(max(cuts,key=lambda t: (np.mean(pos>=t)+np.mean(neg<t),t)))
    cfg=dict(version=17,schema=SCHEMA,sha256=sha(MODEL/'environment.json'),cutoff=cutoff,
             direct_train=int((labels==0).sum()),playback_train=int(labels.sum()),
             dev_direct=int(sum(neg<cutoff)),dev_physical=int(sum(pos>=cutoff)))
    (MODEL/'config.json').write_text(json.dumps(cfg,indent=2))
    print(cfg)


if __name__=='__main__':
    build()
    fit()
