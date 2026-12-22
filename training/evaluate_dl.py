"""Run official pretrained AASIST and compare aligned Phase 5 decisions."""
import argparse
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve

from backend.detectors.dl import AASIST, DIR, SHA, SOURCE, RATE, crop
from training.train_ml import DATA, OUT as ML, operating_point
from training.evaluate_ml import metrics
from training.ml_report import render

OUT = ML.parent/'phase6'


def read(job):
    path, digest = job
    data = (DATA/path).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(path)
    x, sr = sf.read(io.BytesIO(data), dtype='float32')
    if sr != RATE:
        raise ValueError(sr)
    return crop(x)


def score(split, detector, audit, batch_size):
    rows = pd.read_csv(DATA/f'{split}.csv')
    check = audit.loc[rows.utterance_id]
    if not (check.split == split).all() or not np.array_equal(check.label, rows.label):
        raise ValueError('Audit mismatch')
    jobs = list(zip(rows.path, check.sha256))
    scores = []
    cache = OUT/'cache'
    cache.mkdir(exist_ok=True)
    key = SHA + SOURCE + str(detector.device) + str(batch_size) + 'prefix_v1'
    with ThreadPoolExecutor(4) as pool:
        for offset in range(0, len(jobs), 1024):
            block = jobs[offset:offset+1024]
            token = hashlib.sha256((key + repr(block)).encode()).hexdigest()
            path = cache/f'{token}.npy'
            if not path.exists():
                values = []
                samples = pool.map(read, block)
                for start in range(0, len(block), batch_size):
                    batch = np.stack([next(samples) for _ in block[start:start+batch_size]])
                    values.extend(detector.scores(batch))
                with path.with_suffix('.tmp').open('wb') as f:
                    np.save(f, values)
                path.with_suffix('.tmp').replace(path)
            values = np.load(path)
            if values.shape != (len(block),) or not np.isfinite(values).all():
                raise ValueError(path)
            scores.extend(values)
            if offset % 5120 == 0:
                print(split,len(scores),flush=True)
    rows['aasist_raw'] = scores
    return rows


def calibrate(dev):
    roles = json.loads((ML/'selection.json').read_text())['dev_speaker_roles']
    assignment = dev.speaker_id.map(roles)
    if assignment.isna().any():
        raise ValueError('Missing speaker roles')
    cal = dev[assignment == 'calibrate']
    thr = dev[assignment == 'threshold']
    lr = LogisticRegression().fit(cal[['aasist_raw']], cal.target)
    eer, cutoff = operating_point(thr.target, thr.aasist_raw)
    if lr.coef_[0,0] <= 0:
        raise ValueError('Check score polarity')
    info = dict(weights_sha256=SHA, source_commit=SOURCE, slope=float(lr.coef_[0,0]),
                intercept=float(lr.intercept_[0]), cutoff=cutoff, threshold_group_eer=eer,
                calibration_size=len(cal), threshold_size=len(thr))
    (DIR/'calibration.json').write_text(json.dumps(info,indent=2))
    print(info, flush=True)
    return info


def compare(rows, config):
    old = pd.read_csv(ML/'evaluation_predictions.csv')
    if len(rows) != 71237 or not rows.utterance_id.is_unique:
        raise ValueError('Incomplete evaluation')
    for col in ('utterance_id','target','attack_id'):
        if not np.array_equal(rows[col],old[col]):
            raise ValueError(col)
    scores = rows.aasist_raw.to_numpy()
    old['aasist_raw'] = scores
    old['aasist_p'] = expit(config['slope']*scores+config['intercept'])
    old['aasist_decision'] = (scores >= config['cutoff']).astype(int)
    results, curves = {}, {}
    for n in ('logistic','forest','xgboost','aasist'):
        results[n] = metrics(old.target, old[n+'_raw'], old[n+'_p'], old[n+'_decision'])
        curves[n] = roc_curve(old.target, old[n+'_raw'])[:2]
    old.to_csv(OUT/'evaluation_predictions.csv',index=False)
    old[old.target==1].groupby('attack_id')[[n+'_decision' for n in results]].mean().to_csv(OUT/'attack_recall.csv')
    pd.DataFrame(results).T.to_csv(OUT/'metrics.csv',index_label='model')
    (OUT/'metrics.json').write_text(json.dumps(results,indent=2))
    render(OUT, 'logistic', results, curves)
    print(results['aasist'],flush=True)


def main(batch_size, device):
    OUT.mkdir(exist_ok=True)
    detector = AASIST(device)
    print(torch.__version__,detector.device,flush=True)
    audit = pd.read_csv(ML.parent/'phase3/audit.csv',index_col='utterance_id')
    dev = score('dev', detector, audit, batch_size)
    dev[['utterance_id','target','aasist_raw']].to_csv(OUT/'dev_scores.csv',index=False)
    config = calibrate(dev)
    compare(score('eval', detector, audit, batch_size), config)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-size', type=int, default=12)
    parser.add_argument('--device',choices=['cuda','cpu'])
    args = parser.parse_args()
    main(args.batch_size,args.device)
