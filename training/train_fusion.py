"""Development-only fitting. Never reads evaluation scores."""
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from backend.detectors.fusion import ROOT, FILE, NAMES, WEIGHTS, combine, fingerprints
from backend.detectors.ml import load_detector, predict_features
from training.train_ml import DATA, load_split, operating_point

OUT = ROOT/'experiments/phase7'


def fit_methods(raw, p, y):
    methods = {k:dict(weights=w) for k,w in WEIGHTS.items()}
    def objective(w):
        score = p @ w
        return operating_point(y,score)[0], np.mean((score-y)**2)
    grid = [[(1-a)/3]*3+[a] for a in np.arange(1,10)/10]
    methods['weighted'] = dict(weights=min(grid,key=objective))
    scale = StandardScaler().fit(raw)
    lr = LogisticRegression(max_iter=1000).fit(scale.transform(raw),y)
    weights = lr.coef_[0]/scale.scale_
    methods['stack'] = dict(weights=weights.tolist(),bias=float(lr.intercept_[0]-weights@scale.mean_))
    return methods


def select(raw,p,y,speakers):
    # Hold out one mixed and one genuine-only speaker per fold.
    groups = [[],[]]
    for s in np.unique(speakers):
        groups[int(y[speakers==s].max())].append(s)
    if [len(g) for g in groups] != [4,4]:
        raise ValueError('Unexpected development speaker design')
    oof = {}
    for pair in zip(*groups):
        mask = np.isin(speakers,pair)
        for k,m in fit_methods(raw[~mask],p[~mask],y[~mask]).items():
            scores,probs = oof.setdefault(k,(np.zeros(len(y)),np.zeros(len(y))))
            scores[mask],probs[mask] = combine(raw[mask],p[mask],m)
    # Compare probabilities so stack scores have common scale across folds.
    ranks = {k:dict(eer=operating_point(y,v)[0],brier=float(np.mean((v-y)**2)))
             for k,(_,v) in oof.items()}
    return min(ranks,key=lambda k:(ranks[k]['eer'],ranks[k]['brier'])),ranks


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    X,y,ids = load_split('dev')
    rows = pd.read_csv(DATA/'dev.csv')
    dl = pd.read_csv(ROOT/'experiments/phase6/dev_scores.csv')
    if not np.array_equal(ids,dl.utterance_id) or not np.array_equal(y,dl.target):
        raise ValueError('Misaligned AASIST development data')
    roles = json.loads((ROOT/'models/ml/selection.json').read_text())['dev_speaker_roles']
    rows['role'] = rows.speaker_id.map(roles)
    sel,thr = (rows.role.eq(k).to_numpy() for k in ('select','threshold'))
    if sel.sum()!=9658 or thr.sum()!=7593 or rows.role.isna().any():
        raise ValueError('Development split changed')
    for n in NAMES[:-1]:
        rows[n+'_raw'],rows[n+'_p'],rows[n+'_decision'] = predict_features(load_detector(n),X)
    c = json.loads((ROOT/'models/aasist/calibration.json').read_text())
    rows['aasist_raw'] = dl.aasist_raw
    rows['aasist_p'] = expit(c['slope']*dl.aasist_raw+c['intercept'])
    rows['aasist_decision'] = (dl.aasist_raw>=c['cutoff']).astype(int)
    raw,p = [rows[[n+s for n in NAMES]].to_numpy(float) for s in ('_raw','_p')]
    selected,ranks = select(raw[sel],p[sel],y[sel],rows.speaker_id.to_numpy()[sel])
    methods = fit_methods(raw[sel],p[sel],y[sel])
    for k,m in methods.items():
        scores,prob = combine(raw,p,m)
        _,m['cutoff'] = operating_point(y[thr],scores[thr])
        rows[k+'_p'] = prob
    config = dict(order=NAMES,models=fingerprints(),selected=selected,methods=methods,
                  selection_oof=ranks,version=1)
    FILE.parent.mkdir(parents=True,exist_ok=True)
    FILE.write_text(json.dumps(config,indent=2,allow_nan=False))
    (OUT/'selection.json').write_bytes(FILE.read_bytes())
    rows.to_csv(OUT/'dev_scores.csv',index=False)
    print(selected,ranks,methods)


if __name__ == '__main__':
    main()
