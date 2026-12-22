"""Train on direct and simulated loudspeaker recordings, using Phase 13 speaker splits."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json

import numpy as np
from scipy.signal import butter, sosfilt, fftconvolve
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from backend.features import extract_features
from training.phase13_calls import load_sources, ROOT
from training.phase13_fit import metrics

OUT = ROOT / 'experiments/phase14'
MODEL = ROOT / 'models/phase14'


def channel(x, rng):
    # Vary speaker response, mild saturation, room reflections and microphone noise.
    band = [rng.uniform(100, 460), rng.uniform(5000, 7800)]
    x = sosfilt(butter(3, band, fs=16000, btype='bandpass', output='sos'), x)
    drive = rng.uniform(1, 6)
    x = np.tanh(drive*x)/drive
    t = np.arange(8000)/16000
    tail = rng.normal(size=len(t))*np.exp(-6.91*t/rng.uniform(.15, .65))
    tail[:80] = 0
    tail *= rng.uniform(.1, .8)/np.linalg.norm(tail)
    tail[0] = 1
    x = fftconvolve(x, tail)[:len(x)]
    return x + rng.normal(size=len(x))*x.std()*10**(-rng.uniform(15, 40)/20)


def signal(pools, task):
    role, domain, label, playback, seed = task
    rng = np.random.default_rng(seed)
    choices = pools[role, domain, label]
    size = int(rng.integers(12, 41))*16000
    parts = []
    n = 0
    while n < size:
        a = choices[rng.integers(len(choices))]
        pause = np.zeros(rng.integers(0, 8000), dtype='float32')
        parts.extend([a*rng.uniform(.025, .1)/(a.std()+1e-6), pause])
        n += len(a)+len(pause)
    x = np.concatenate(parts)[:size]
    if playback:
        x = channel(x, rng)
    return (x/max(1., np.abs(x).max())).astype('float32')


def main():
    OUT.mkdir(exist_ok=True)
    MODEL.mkdir(exist_ok=True)
    pools = load_sources()
    tasks = [(role, domain, label, play, seed)
             for seed, (role, domain, label, play) in enumerate(
                 ((r,d,y,p) for r,n in [('train',90),('test',30)] for d in ('wild','la')
                  for y in (0,1) for p in (True,False) for _ in range(n)), 140000)]
    with threadpool_limits(limits=1), ThreadPoolExecutor(4) as executor:
        rows = []
        for i, row in enumerate(executor.map(lambda task: extract_features(signal(pools, task)),tasks)):
            rows.append(row)
            if i%100==0:
                print(i,flush=True)
    x = np.stack(rows)
    train, wild, y, playback = map(np.array,zip(*[(r=='train',d=='wild',y,p) for r,d,y,p,_ in tasks]))
    np.savez(OUT/'features.npz',x=x,y=y,train=train,wild=wild,playback=playback)
    model = XGBClassifier(n_jobs=4,n_estimators=130,max_depth=3,learning_rate=.08,
                          subsample=.85,colsample_bytree=.7,random_state=1414)
    model.fit(x[train],y[train])
    path = MODEL/'room.json'
    model.save_model(path)
    old = XGBClassifier(n_jobs=2)
    old.load_model(ROOT/'models/phase13/acoustic.json')
    report = {}
    for group,mask in [('direct',~playback),('playback',playback),('wild',wild),('la',~wild)]:
        z = mask & ~train
        report[group] = dict(acoustic=metrics(y[z],old.predict(x[z])),room=metrics(y[z],model.predict(x[z])))
    report['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    (OUT/'comparison.json').write_text(json.dumps(report,indent=2))
    print(report)


if __name__ == '__main__':
    main()

