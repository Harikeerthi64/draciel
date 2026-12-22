"""Select by development EER. Evaluation is a separate command."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from training.verify_features import DATA, load_split, FEATURE_NAMES
from backend.detectors.ml import raw_score, MODEL_DIR

OUT = Path(__file__).resolve().parents[1]/'experiments/phase5'
SEED = 42


def operating_point(y, scores):
    fp, tp, cut = roc_curve(y, scores, drop_intermediate=False)
    diff = fp + tp - 1
    i = np.searchsorted(diff, 0)
    eer = np.interp(0, diff[i-1:i+1], fp[i-1:i+1])
    k = min((j for j in (i-1, i) if j > 0), key=lambda j: (abs(diff[j]), fp[j]))
    return float(eer), float(cut[k])


def partition():
    dev = pd.read_csv(DATA/'dev.csv')
    roles = {}
    rng = np.random.default_rng(SEED)
    # Some speakers have only genuine speech. Balance both speaker groups.
    types = dev.groupby('speaker_id').target.max()
    for t in (0, 1):
        speakers = rng.permutation(types[types == t].index)
        for role, subset in zip(['select','calibrate','threshold'], np.split(speakers,[4,7])):
            roles.update(dict.fromkeys(subset, role))
    return dev.speaker_id.map(roles).to_numpy(), roles


def candidates():
    yield 'logistic', make_pipeline(StandardScaler(), LogisticRegression(
        C=.1, class_weight='balanced', max_iter=1500, random_state=SEED))
    yield 'forest', RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
        class_weight='balanced_subsample', random_state=SEED, n_jobs=8)
    for depth in (4, 7):
        yield 'xgboost', XGBClassifier(n_estimators=350, learning_rate=.08,
            max_depth=depth, min_child_weight=2, subsample=.85, colsample_bytree=.7,
            tree_method='hist', max_bin=128, eval_metric='logloss', early_stopping_rounds=30,
            n_jobs=8, random_state=SEED)


def train():
    OUT.mkdir(exist_ok=True, parents=True)
    MODEL_DIR.mkdir(exist_ok=True, parents=True)
    X, y, _ = load_split('train')
    D, labels, _ = load_split('dev')
    role, groups = partition()
    sel, cal, thr = (role == name for name in ('select','calibrate','threshold'))
    best, trials = {}, []
    for name, model in candidates():
        print('Fitting', name, getattr(model,'max_depth',None), flush=True)
        details = {'name': name}
        if name == 'xgboost':
            model.fit(X,y,sample_weight=compute_sample_weight('balanced',y),
                      eval_set=[(D[sel],labels[sel])],verbose=False)
            details.update(depth=model.max_depth, trees=model.best_iteration+1)
        else:
            model.fit(X,y)
        scores = raw_score(model, D)
        eer, _ = operating_point(labels[sel], scores[sel])
        details.update(selection_eer=eer)
        trials.append(details)
        print(details, flush=True)
        if name not in best or eer < best[name][0]:
            best[name] = (eer, model, scores, details)
    primary = min(best, key=lambda n: best[n][0])
    for name, (_, model, scores, details) in best.items():
        calibrator = LogisticRegression(max_iter=500).fit(scores[cal,None],labels[cal])
        _, cutoff = operating_point(labels[thr], scores[thr])
        artifact = dict(model=model, calibrator=calibrator, cutoff=cutoff,
                        feature_names=FEATURE_NAMES, name=name)
        joblib.dump(artifact, MODEL_DIR/f'{name}.joblib')
        if name == 'xgboost':
            model.save_model(MODEL_DIR/'xgboost.json')
    config = dict(primary=primary, dev_speaker_roles=groups, trials=trials)
    (MODEL_DIR/'selection.json').write_text(json.dumps(config,indent=2))
    (OUT/'selection.json').write_text(json.dumps(config,indent=2))
    print('Selected',primary)


if __name__ == '__main__':
    with threadpool_limits(limits=2, user_api='blas'):
        train()
