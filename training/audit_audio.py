"""Run with python -m training.audit_audio from project root."""
import csv
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import numpy as np

from backend.preprocessing import prepare_audio

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'datasets/ASVspoof2019_LA'


def check(row):
    result = prepare_audio(DATA / row['path'])
    report = result.report
    if (report['frames'] != int(row['frames']) or result.samples.dtype != np.float32
            or report['sample_rate'] != 16000 or report['segments'][-1]['end'] != len(result.samples)):
        raise ValueError(row['path'])
    for clip in result.segments():
        if clip.shape != (64000,) or not np.isfinite(clip).all():
            raise ValueError(row['path'])
    q = report['quality']
    return dict(split=row['split'], label=row['label'], utterance_id=row['utterance_id'],
                sha256=report['original']['sha256'], segments=len(report['segments']),
                speech_seconds=q['speech_seconds'], coverage=q['speech_coverage'],
                status=q['status'], flags=' '.join(q['flags']))


def main():
    folder = ROOT / 'experiments/phase3'
    folder.mkdir(parents=True, exist_ok=True)
    stats = {}
    total = 0
    with ThreadPoolExecutor(6) as pool, (DATA/'metadata.csv').open() as source, (
            folder/'audit.tmp').open('w', newline='') as out:
        rows = csv.DictReader(source)
        while batch := list(islice(rows, 256)):
            for r in pool.map(check, batch):
                if not total:
                    writer = csv.DictWriter(out, fieldnames=r.keys())
                    writer.writeheader()
                writer.writerow(r)
                counts = stats.setdefault(r['split'], Counter())
                counts.update([r['label'], r['status'], *r['flags'].split()])
                counts['segments'] += r['segments']
                total += 1
            if total % 10240 == 0:
                print(total, flush=True)
    if total != 121461:
        raise ValueError(total)
    (folder/'audit.tmp').replace(folder/'audit.csv')
    (folder/'summary.json').write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == '__main__':
    main()
