"""Paired MP3 sensitivity check. Uses only public ASVspoof trials and frozen detectors."""
from io import BytesIO
from pathlib import Path
import json
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly
from scipy.special import expit
from backend.detectors.dl import AASIST, crop, DIR
from backend.detectors.ml import load_detector, predict_features
from backend.detectors.fusion import NAMES, combine, load_config
from backend.features import extract_features
from backend.preprocessing import prepare_audio


def main():
    root = Path(__file__).resolve().parents[1]
    data = root / 'datasets/ASVspoof2019_LA'
    trials = pd.read_csv(data / 'eval.csv').groupby('target').sample(n=50, random_state=42)
    out = root / 'experiments/codec_check'
    out.mkdir(exist_ok=True)
    cfg = load_config()
    method = cfg['methods'][cfg['selected']]
    meta, features, waves = [], [], []
    for row in trials.itertuples():
        samples, rate = sf.read(data / row.path, dtype='float32')
        assert rate == 16000
        signal = resample_poly(samples, 441, 160)
        for fmt in ('WAV', 'MP3'):
            stream = BytesIO()
            sf.write(stream, signal, 44100, format=fmt)
            audio = prepare_audio(stream.getvalue(), 'test.' + fmt.lower())
            meta.append(dict(id=row.utterance_id, target=row.target, format=fmt,
                             quality=audio.report['quality']['status']))
            features.append(extract_features(audio.samples))
            waves.append(crop(audio.samples))
    frame = pd.DataFrame(meta)
    raw, probs = [], []
    for name in NAMES[:-1]:
        scores, probability, labels = predict_features(load_detector(name), features)
        frame[name] = labels
        raw.append(scores)
        probs.append(probability)
    detector = AASIST()
    scores = np.concatenate([detector.scores(np.stack(waves[i:i+8])) for i in range(0,len(waves),8)])
    cal = json.loads((DIR/'calibration.json').read_text())
    frame['aasist'] = (scores >= cal['cutoff']).astype(int)
    probs.append(expit(cal['slope'] * scores + cal['intercept']))
    stacked, _ = combine(np.column_stack([*raw, scores]), np.column_stack(probs), method)
    frame['stack'] = (stacked >= method['cutoff']).astype(int)
    frame['all_synthetic'] = frame[[*NAMES,'stack']].eq(1).all(axis=1)
    frame.to_csv(out/'paired.csv', index=False)
    print(frame.groupby(['target','format','quality'])[[*NAMES,'stack','all_synthetic']].sum().to_string())
    print(frame.groupby(['target','format','quality']).size())


if __name__ == '__main__':
    main()
