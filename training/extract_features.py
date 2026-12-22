"""Run as python -m training.extract_features. Resume at verified batch boundaries."""
import argparse
import csv
import hashlib
import io
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from backend.features import FEATURE_NAMES, extract_features

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'datasets/ASVspoof2019_LA'
OUT = ROOT/'experiments/phase4'
SPLITS = ('train', 'dev', 'eval')


def worker(job):
    name, digest, frames = job
    data = (DATA/name).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'File changed since phase 3: {name}')
    x, rate = sf.read(io.BytesIO(data), dtype='float32')
    if len(x) != frames or np.max(np.abs(x)) > 1:
        raise ValueError(name)
    return extract_features(x, rate)


def build(split, pool, audit):
    with (DATA/f'{split}.csv').open() as f:
        rows = list(csv.DictReader(f))
    ids = np.array([r['utterance_id'] for r in rows])
    y = np.array([int(r['target']) for r in rows], dtype='uint8')
    jobs = []
    for r in rows:
        key = (split, r['label'], r['utterance_id'])
        if r['split'] != split or {'spoof':'1','bonafide':'0'}[r['label']] != r['target']:
            raise ValueError(key)
        jobs.append((r['path'], audit[key], int(r['frames'])))
    if len(set(ids)) != len(rows):
        raise ValueError('Duplicate utterance')
    code = (ROOT/'backend/features/extractor.py').read_bytes() + Path(__file__).read_bytes()
    cache = OUT/'cache'
    cache.mkdir(parents=True, exist_ok=True)
    X = np.empty((len(rows), len(FEATURE_NAMES)), dtype='float32')
    for start in range(0, len(rows), 1024):
        batch = jobs[start:start+1024]
        key = hashlib.sha256(code + repr(batch).encode()).hexdigest()
        path = cache/f'{key}.npy'
        if not path.exists():
            block = np.stack(list(pool.map(worker, batch, chunksize=8)))
            with path.with_suffix('.tmp').open('wb') as file:
                np.save(file, block)
            path.with_suffix('.tmp').replace(path)
        block = np.load(path)
        if block.shape != (len(batch), X.shape[1]) or not np.isfinite(block).all():
            raise ValueError(path)
        X[start:start+len(batch)] = block
        if start % 5120 == 0:
            print(split, start + len(batch), '/', len(rows), flush=True)
    tmp = OUT/f'{split}.tmp'
    with tmp.open('wb') as f:
        np.savez(f, X=X, y=y, utterance_id=ids, feature_names=FEATURE_NAMES)
    tmp.replace(OUT/f'{split}.npz')
    print(split, X.shape, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    for var in ['OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS']:
        os.environ[var] = '1'
    with (ROOT/'experiments/phase3/audit.csv').open() as f:
        audit = {(r['split'], r['label'], r['utterance_id']):r['sha256'] for r in csv.DictReader(f)}
    with ProcessPoolExecutor(args.workers) as pool:
        for split in SPLITS:
            build(split, pool, audit)
