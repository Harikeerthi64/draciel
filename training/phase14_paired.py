"""Paired single-speaker stress test for the installed recording policy."""
import json
from io import BytesIO

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from backend.detectors.dl import AASIST
from backend.evidence.collector import analyze
from training.phase14_room import ROOT, OUT, channel


def main():
    torch.set_num_threads(3)
    net = AASIST()
    folder = ROOT / 'datasets/ASVspoof2019_LA'
    df = pd.read_csv(folder / 'eval.csv')
    # Exclude the Phase 13 trial sample and Phase 14 mixture source pool.
    df = df.drop(df.groupby('target').sample(n=40, random_state=1313).index)
    df = df.drop(df.groupby('target').sample(n=800, random_state=1314).index)
    paired = df.groupby(['speaker_id', 'target']).duration_seconds.sum().unstack().dropna()
    speakers = paired[paired.min(axis=1) >= 16].sample(n=6, random_state=1814).index
    OUT.mkdir(exist_ok=True)
    with (OUT / 'paired_speakers.jsonl').open('w') as out:
        for i, speaker in enumerate(speakers):
            for label in (0, 1):
                group = df[(df.speaker_id == speaker) & (df.target == label)]
                if label:
                    attack = group.groupby('attack_id').duration_seconds.sum()
                    choices = sorted(attack[attack >= 16].index)
                    if choices:
                        group = group[group.attack_id == choices[i % len(choices)]]
                clips, ids, attacks = [], [], []
                for row in group.sample(frac=1, random_state=1814).itertuples():
                    x, rate = sf.read(folder / row.path, dtype='float32')
                    assert rate == 16000 and x.ndim == 1
                    clips.append(x)
                    ids.append(row.utterance_id)
                    attacks.append(row.attack_id)
                    if sum(map(len, clips)) >= 14*rate:
                        break
                clean = np.concatenate(clips)[:14*rate]
                clean = clean * (.055 / max(clean.std(), 1e-6))
                for condition in ('direct', 'playback'):
                    x = clean if condition == 'direct' else channel(clean, np.random.default_rng(1814+i))
                    stream = BytesIO()
                    sf.write(stream, x / max(1., abs(x).max()), rate, format='WAV')
                    e = analyze(stream.getvalue(), 'sample.wav', detector=net)['evidence']
                    result = e.get('E12', {})
                    expected = ('genuine','synthetic')[label]
                    entry = dict(speaker=speaker, ids=ids, attacks=attacks, condition=condition,
                                 expected=expected, prediction=result.get('prediction','skipped'),
                                 score=result.get('score'), branch=result.get('room',{}).get('branch'),
                                 review=result.get('review_reasons',[]))
                    print(json.dumps(entry), file=out, flush=True)
                    print(speaker, condition, expected, entry['prediction'], flush=True)
    summarize()


def summarize():
    rows = [json.loads(line) for line in (OUT / 'paired_speakers.jsonl').read_text().splitlines()]
    pairs = {}
    for row in rows:
        key = row['speaker'], row['expected']
        pairs.setdefault(key, {})[row['condition']] = row
    if len(rows) != 24 or len(pairs) != 12:
        raise ValueError('Incomplete paired trial')
    for pair in pairs.values():
        if pair['direct']['ids'] != pair['playback']['ids']:
            raise ValueError('Mismatched source utterances')
    results = {}
    for condition in ('direct', 'playback'):
        subset = [r for r in rows if r['condition'] == condition]
        results[condition] = {
            label: {outcome: sum(r['expected'] == label and r['prediction'] == outcome for r in subset)
                    for outcome in ('genuine', 'synthetic', 'skipped')}
            for label in ('genuine', 'synthetic')}
    results['changed_predictions'] = sum(
        p['direct']['prediction'] != p['playback']['prediction'] for p in pairs.values())
    print(results)
    (OUT / 'paired_summary.json').write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
