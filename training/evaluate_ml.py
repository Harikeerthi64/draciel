"""Score the frozen detectors without changing selection or thresholds."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve)
from scipy.special import expit

from backend.detectors.ml import load_detector, predict_features, MODEL_DIR
from training.train_ml import OUT, operating_point, DATA, load_split


def metrics(y, scores, prob, predicted):
    tn, fp, fn, tp = map(int, confusion_matrix(y, predicted, labels=[0,1]).ravel())
    eer, _ = operating_point(y, scores)
    return dict(accuracy=accuracy_score(y,predicted), balanced_accuracy=balanced_accuracy_score(y,predicted),
                precision=precision_score(y,predicted,zero_division=0), recall=recall_score(y,predicted),
                f1=f1_score(y,predicted), roc_auc=roc_auc_score(y,scores), eer=eer,
                false_positive_rate=fp/(tn+fp), miss_rate=fn/(fn+tp),
                brier=brier_score_loss(y,prob), tn=tn,fp=fp,fn=fn,tp=tp)


def main():
    selection = json.loads((MODEL_DIR/'selection.json').read_text())
    X, y, ids = load_split('eval')
    rows = pd.read_csv(DATA/'eval.csv')[['utterance_id','attack_id','target']]
    if not np.array_equal(ids, rows.utterance_id):
        raise ValueError('Misaligned IDs')
    results, curves = {}, {}
    for name in ['logistic','forest','xgboost']:
        b = load_detector(name)
        scores, prob, predicted = predict_features(b, X)
        m = metrics(y,scores,prob,predicted)
        m.update(raw_cutoff=b['cutoff'], probability_cutoff=float(
            b['calibrator'].predict_proba([[b['cutoff']]])[0,1]),
            uncalibrated_brier=brier_score_loss(y, scores if name=='forest' else expit(scores)))
        results[name] = m
        rows[name+'_raw'] = scores
        rows[name+'_p'] = prob
        rows[name+'_decision'] = predicted
        fp, tp, _ = roc_curve(y,scores)
        curves[name] = (fp,tp)
        print(name,m,flush=True)
    rows.to_csv(OUT/'evaluation_predictions.csv',index=False)
    columns = [n+'_decision' for n in results]
    rows[rows.target==1].groupby('attack_id')[columns].mean().to_csv(OUT/'attack_recall.csv')
    pd.DataFrame(results).T.to_csv(OUT/'metrics.csv',index_label='model')
    (OUT/'metrics.json').write_text(json.dumps(results,indent=2))
    from training.ml_report import render
    render(OUT, selection['primary'], results, curves)


if __name__ == '__main__':
    main()
