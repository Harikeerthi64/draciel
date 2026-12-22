"""Fit an additional acoustic detector on two domains and codec/noise variants."""
from io import BytesIO
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier
from backend.features import extract_features
from backend.preprocessing.pipeline import downsample

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'experiments/phase13'


def example(item):
    key, data, y, seed = item
    x, rate = sf.read(BytesIO(data), dtype='float32')
    assert x.ndim == 1 and rate == 16000
    rng = np.random.default_rng(seed)
    noisy = x + rng.normal(size=len(x)).astype('f')*np.std(x)*10**(-rng.uniform(14,35)/20)
    buf = BytesIO()
    sf.write(buf, resample_poly(noisy,441,160),44100,format='MP3')
    aug = downsample(sf.read(BytesIO(buf.getvalue()),dtype='float32')[0],44100)
    return key, y, extract_features(x), extract_features(aug)


def build(transform=example, name='acoustic'):
    OUT.mkdir(exist_ok=True)
    d = pd.read_parquet(ROOT/'datasets/InTheWild/test-00000-of-00008.parquet')
    d['speaker'] = d.notes.map(lambda s:json.loads(s)['speaker'])
    d['id'] = d.notes.map(lambda s:json.loads(s)['utterance_id'])
    names = sorted(d.speaker.unique())
    rng = np.random.default_rng(1313)
    rng.shuffle(names)
    train = d[d.speaker.isin(names[::2])]
    valid = train.groupby('label').sample(n=80,random_state=1313)
    test = d[d.speaker.isin(names[1::2])].groupby('label').sample(n=60,random_state=1313)
    train = train.drop(index=valid.index)
    assert set(train.speaker).isdisjoint(test.speaker)
    tasks = [(r.id,r.audio['bytes'],r.label,r.Index) for r in pd.concat([train,valid,test]).itertuples()]
    la = ROOT/'datasets/ASVspoof2019_LA'
    original = pd.read_csv(la/'train.csv').groupby('target').sample(n=650,random_state=1313)
    train_ids = set(train.id) | set(original.utterance_id)
    for part in [original]+[pd.read_csv(la/(p+'.csv')).groupby('target').sample(n=40,random_state=1313)
                             for p in ('dev','eval')]:
        tasks.extend((r.utterance_id,(la/r.path).read_bytes(),r.target,r.Index+5000) for r in part.itertuples())
    with threadpool_limits(limits=1), ThreadPoolExecutor(4) as pool:
        results = list(pool.map(transform,tasks))
    ids,y,x,aug = map(np.asarray,zip(*results))
    mask = np.isin(ids,list(train_ids))
    assert len(set(ids))==len(ids)
    np.savez(OUT/(name+'.npz'),ids=ids,y=y,x=x,aug=aug,mask=mask)


def fit(name='acoustic'):
    f = np.load(OUT/(name+'.npz'))
    ids,y,x,aug,mask = [f[k] for k in ('ids','y','x','aug','mask')]
    weights = np.zeros(len(ids))
    for is_la in [True,False]:
        for target in [0,1]:
            group = mask & (np.char.startswith(ids,'LA_')==is_la) & (y==target)
            weights[group] = mask.sum()/(4*group.sum())
            print('LA' if is_la else 'wild',target,group.sum())
    clf = XGBClassifier(n_jobs=4,max_depth=4,n_estimators=180,learning_rate=.08,
                        subsample=.85,colsample_bytree=.7,random_state=1313)
    clf.fit(np.vstack([x[mask],aug[mask]]),np.tile(y[mask],2),sample_weight=np.tile(weights[mask],2))
    path = ROOT/'models/phase13'
    path.mkdir(exist_ok=True)
    clf.save_model(path/(name+'.json'))
    raw = clf.predict(x[~mask],output_margin=True)
    (OUT/(name+'_scores.json')).write_text(json.dumps(dict(zip(ids[~mask],raw.tolist()))))
    return clf


if __name__=='__main__':
    build()
    fit()

