"""Validate feature matrices against official manifests and export training diagnostics."""
import csv
import json

import numpy as np
import xgboost as xgb

from backend.features import FEATURE_NAMES
from training.extract_features import OUT, DATA, SPLITS


def load_split(split):
    if split not in SPLITS:
        raise ValueError(split)
    with np.load(OUT/f'{split}.npz', allow_pickle=False) as pack:
        X, y, ids = pack['X'], pack['y'], pack['utterance_id']
        names = tuple(pack['feature_names'].tolist())
    with (DATA/f'{split}.csv').open() as f:
        rows = list(csv.DictReader(f))
    if (names != FEATURE_NAMES or X.shape != (len(rows), len(names))
            or X.dtype != np.float32 or not np.isfinite(X).all()
            or ids.tolist() != [r['utterance_id'] for r in rows]
            or y.tolist() != [int(r['target']) for r in rows]):
        raise ValueError(f'Invalid feature matrix: {split}')
    return X, y, ids


def compare(X, y):
    # Training-only visualization; class proportions are normalized independently.
    groups = [X[y == k] for k in (0,1)]
    with (OUT/'training_statistics.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['feature','bonafide_mean','bonafide_std','spoof_mean','spoof_std'])
        writer.writerows(zip(FEATURE_NAMES, *(v for g in groups for v in
                             (g.mean(axis=0, dtype=float), g.std(axis=0, dtype=float)))))
    hist = {}
    for i, name in enumerate(FEATURE_NAMES):
        bounds = np.histogram_bin_edges(X[:,i].astype(float), bins=40)
        hist[name] = [bounds.tolist()] + [(np.histogram(g[:,i].astype(float), bounds)[0]/len(g)).tolist()
                                          for g in groups]
    template = (DATA.parents[1]/'docs/feature_preview.html').read_text(encoding='utf8')
    (OUT/'preview.html').write_text(template.replace('/*DATA*/{}', json.dumps(hist)), encoding='utf8')


def main():
    summary = {}
    seen = set()
    for split in SPLITS:
        X, y, ids = load_split(split)
        seen.update(ids.tolist())
        matrix = xgb.DMatrix(X, label=y, feature_names=list(FEATURE_NAMES), nthread=4)
        if (matrix.num_row(), matrix.num_col()) != X.shape or matrix.num_nonmissing() != X.size:
            raise ValueError(split)
        summary[split] = dict(rows=len(y), features=X.shape[1], bonafide=int((y==0).sum()),
                              spoof=int(y.sum()), missing=0, xgboost_dmatrix=True)
        if split == 'train':
            summary[split]['constant_columns'] = int((np.ptp(X, axis=0)==0).sum())
            compare(X, y)
        print(split, summary[split], flush=True)
        del matrix, X
    if len(seen) != 121461 or len(seen) != sum(s['rows'] for s in summary.values()):
        raise ValueError('Unexpected or duplicate IDs')
    (OUT/'summary.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
