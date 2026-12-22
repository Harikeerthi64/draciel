"""Pretrained AASIST, with synthetic-positive scores throughout our API."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
import torch

from backend.preprocessing import prepare_audio
from .aasist.AASIST import Model

SOURCE = 'a04c9863f63d44471dde8a6abcb3b082b07cd1d1'
SHA = '51d2d9cf0738172f61e2a384ec50a54a55363240f67c971ed55a92435bc1a1c0'
DIR = Path(__file__).resolve().parents[2]/'models/aasist'
CONFIG = json.loads(Path(__file__).with_name('aasist').joinpath('AASIST.conf').read_text())['model_config']
LENGTH = CONFIG['nb_samp']
RATE = 16000


def crop(x):
    """Official evaluation prefix crop or cyclic repetition."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Expected finite non-empty mono audio')
    return x[:LENGTH] if len(x) >= LENGTH else np.resize(x, LENGTH)


def spans(n):
    # Anchor the last full window at the end to avoid an artificial repeated tail.
    if n <= 0:
        raise ValueError('Empty recording')
    last = max(0, n-LENGTH)
    for start in range(0, last, LENGTH//2):
        yield start, start+LENGTH
    yield last, n


class AASIST:
    def __init__(self, device=None):
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        data = (DIR/'AASIST.pth').read_bytes()
        if hashlib.sha256(data).hexdigest() != SHA:
            raise ValueError('Unexpected AASIST weights')
        self.model = Model(CONFIG)
        self.model.load_state_dict(torch.load(io.BytesIO(data), map_location='cpu', weights_only=True))
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def scores(self, batch):
        x = torch.as_tensor(batch, device=self.device, dtype=torch.float32)
        if x.ndim != 2 or x.shape[1] != LENGTH:
            raise ValueError('Expected a batch of 64600-sample waveforms')
        _, logits = self.model(x)
        # Official score is class 1 (bonafide). Reverse for spoof-positive ROC.
        scores = -logits[:,1].cpu().numpy().astype(float)
        if not np.isfinite(scores).all():
            raise ValueError('Non-finite AASIST output')
        return scores


def decision(score, calibration):
    return dict(raw_score=float(score),
                synthetic_probability=float(expit(calibration['slope']*score + calibration['intercept'])),
                prediction='synthetic' if score >= calibration['cutoff'] else 'genuine')


def predict_audio(source, filename=None, *, detector=None):
    return predict_prepared(prepare_audio(source, filename), detector=detector)


def predict_prepared(audio, *, detector=None):
    report = audio.report
    result = dict(case_id=report['case_id'], sha256=report['original']['sha256'],
                  quality=report['quality'], model='AASIST', weights_sha256=SHA)
    if result['quality']['status'] != 'ok':
        return dict(result, prediction='review', synthetic_probability=None, segments=[])
    config = json.loads((DIR/'calibration.json').read_text())
    if config['weights_sha256'] != SHA:
        raise ValueError('Calibration mismatch')
    detector = detector or AASIST()
    x = audio.samples
    intervals = list(spans(len(x)))
    segments = []
    for i in range(0, len(intervals), 8):
        group = intervals[i:i+8]
        scores = detector.scores(np.stack([crop(x[a:b]) for a,b in group]))
        for (a,b), score in zip(group, scores):
            segments.append(dict(start_seconds=a/RATE, end_seconds=b/RATE,
                                 **decision(score, config)))
    return dict(result, **decision(segments[0]['raw_score'], config),
                raw_threshold=config['cutoff'], segments=segments,
                segment_disagreement=len({s['prediction'] for s in segments}) > 1,
                scope='Official first 64600 samples, repeating short audio. Other windows are exploratory.',
                warning='Development-calibrated estimates. Segment localization is unvalidated.')


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('audio')
    print(json.dumps(predict_audio(p.parse_args().audio), indent=2))
