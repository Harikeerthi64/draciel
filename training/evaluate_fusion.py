"""Compare frozen fusion methods with Phase 6 baselines on identical trials."""
import json
import numpy as np
import pandas as pd

from backend.detectors.fusion import ROOT,NAMES,combine,load_config,review_mask
from training.train_fusion import OUT, DATA
from training.evaluate_ml import metrics


def main():
    cfg = load_config()
    d = pd.read_csv(ROOT/'experiments/phase6/evaluation_predictions.csv',float_precision='round_trip')
    manifest = pd.read_csv(DATA/'eval.csv')
    keys = ['utterance_id','target','attack_id']
    if len(d)!=71237 or not d.utterance_id.is_unique or not d[keys].equals(manifest[keys]):
        raise ValueError('Trial mismatch')
    y = d.target.to_numpy()
    raw,p,votes = [d[[n+s for n in NAMES]].to_numpy() for s in ('_raw','_p','_decision')]
    if not np.isin(votes,[0,1]).all():
        raise ValueError('Bad labels')
    results = {n:metrics(y,raw[:,i],p[:,i],votes[:,i]) for i,n in enumerate(NAMES)}
    for n,m in cfg['methods'].items():
        s,v = combine(raw,p,m)
        label = (s>=m['cutoff']).astype(int)
        d[n+'_raw'], d[n+'_p'], d[n+'_decision'] = s,v,label
        results[n] = metrics(y,s,v,label)
    label = d[cfg['selected']+'_decision'].to_numpy()
    d['synthetic_votes'] = votes.sum(axis=1)
    review = review_mask(votes,label)
    d['review'] = review
    accepted = ~review
    summary = dict(selected=cfg['selected'], reviewed=int(review.sum()),coverage=float(accepted.mean()),
                   accepted_errors=int((accepted & (label!=y)).sum()),
                   selective_error=float((label[accepted]!=y[accepted]).mean()),
                   accepted_genuine=int((accepted & (y==0)).sum()),
                   accepted_synthetic=int((accepted & (y==1)).sum()))
    (OUT/'review.json').write_text(json.dumps(summary,indent=2))
    d.to_csv(OUT/'predictions.csv',index=False)
    cols = [n+'_decision' for n in results]
    d[d.target==1].groupby('attack_id')[cols].mean().to_csv(OUT/'attack_recall.csv')
    table = pd.DataFrame(results).T
    table.to_csv(OUT/'metrics.csv',index_label='model')
    (OUT/'metrics.json').write_text(json.dumps(results,indent=2))
    print(table[['accuracy','balanced_accuracy','recall','f1','roc_auc','eer','brier','fp','fn']].to_string())
    print(summary)


if __name__ == '__main__':
    main()
