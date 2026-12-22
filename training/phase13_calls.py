"""Stress test on long simulated calls. Clips in a call always share a label.
Source speakers of test calls are held out from fitting. Synthetic mixtures
reuse clips within splits, so the number of independent trials is smaller.
"""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import hashlib
import json
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly, butter, sosfilt
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier
from backend.detectors.telephone import features, bandwidth
from training.phase13_acoustic import ROOT, OUT
from training.phase13_fit import metrics


def load_sources():
    df = pd.read_parquet(ROOT/'datasets/InTheWild/test-00000-of-00008.parquet')
    df['speaker'] = df.notes.map(lambda s: json.loads(s)['speaker'])
    names = sorted(df.speaker.unique())
    np.random.default_rng(1313).shuffle(names)
    dt = df[df.speaker.isin(names[::2])]
    dt = dt.drop(dt.groupby('label').sample(n=80,random_state=1313).index)
    test = df[df.speaker.isin(names[1::2])]
    test = test.drop(test.groupby('label').sample(n=60,random_state=1313).index)
    pools = {}
    for role,group,split in [('train',dt,'train'),('test',test,'eval')]:
        la=ROOT/'datasets/ASVspoof2019_LA'
        g=pd.read_csv(la/(split+'.csv'))
        if role=='test':
            g=g.drop(g.groupby('target').sample(n=40,random_state=1313).index)
        for label in (0,1):
            pools[role,'wild',label]=[sf.read(BytesIO(b['bytes']),dtype='float32')[0]
                for b in group[group.label==label].audio]
            pools[role,'la',label]=[sf.read(la/p,dtype='float32')[0] for p in
                g[g.target==label].sample(n=800,random_state=1314).path]
    return pools


def simulate(item):
    role,source,label,seed = item
    rng=np.random.default_rng(seed)
    choices=pools[role,source,label]
    length=rng.integers(12,61)*16000
    parts=[]
    n=0
    while n<length:
        a=choices[rng.integers(len(choices))]
        a=a/(np.std(a)+1e-6)*rng.uniform(.03,.095)
        pause=np.zeros(rng.integers(0,6400),dtype='float32')
        parts.extend([a,pause])
        n+=len(a)+len(pause)
    x=np.concatenate(parts)[:length]
    x+=rng.normal(size=len(x)).astype('float32')*np.std(x)*10**(-rng.uniform(14,38)/20)
    x=sosfilt(butter(3,rng.uniform(100,320),fs=16000,btype='highpass',output='sos'),x).astype('float32')
    narrow=resample_poly(x,1,2)
    b=BytesIO()
    sf.write(b,narrow,8000,format='WAV',subtype=rng.choice(['PCM_16','ULAW','ALAW']))
    y=sf.read(BytesIO(b.getvalue()),dtype='float32')[0]
    x=resample_poly(y,2,1)
    if role=='test' or rng.random()<.5:
        buf=BytesIO()
        sf.write(buf,x,16000,format='MP3')
        x=sf.read(BytesIO(buf.getvalue()),dtype='float32')[0]
    return features(x),bandwidth(x)['narrow']


if __name__=='__main__':
    pools=load_sources()
    tasks=[(r,s,y,17000+j+1000*i+3000*y+6000*(r=='test'))
           for r,n in [('train',120),('test',40)] for i,s in enumerate(('la','wild'))
           for y in (0,1) for j in range(n)]
    with threadpool_limits(limits=1), ThreadPoolExecutor(4) as pool:
        x,route=map(np.asarray,zip(*pool.map(simulate,tasks)))
    train=np.array([r=='train' for r,s,y,j in tasks])
    la=np.array([s=='la' for r,s,y,j in tasks])
    y=np.array([y for r,s,y,j in tasks])
    np.savez(OUT/'calls.npz',x=x,y=y,train=train,route=route,la=la)
    clf=XGBClassifier(n_jobs=4,n_estimators=130,learning_rate=.08,max_depth=3,
                      subsample=.85,colsample_bytree=.7,random_state=1313)
    clf.fit(x[train],y[train])
    folder=ROOT/'models/phase13'
    clf.save_model(folder/'calls.json')
    (folder/'calls.sha256.json').write_text(json.dumps(dict(
        sha256=hashlib.sha256((folder/'calls.json').read_bytes()).hexdigest())))
    ref=XGBClassifier(n_jobs=2)
    ref.load_model(folder/'telephone.json')
    result={}
    for name,mask in [('la',la),('wild',~la)]:
        z=~train & mask
        result[name]=dict(narrow_detected=int(route[z].sum()),
            short=metrics(y[z],ref.predict(x[z])),long=metrics(y[z],clf.predict(x[z])))
        if len(np.unique(y[z&route]))==2:
            z=z&route
            result[name]['routed']=metrics(y[z],clf.predict(x[z]))
    print(result)
    (OUT/'calls_test.json').write_text(json.dumps(result,indent=2))

