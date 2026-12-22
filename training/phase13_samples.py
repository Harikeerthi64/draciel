"""Prepare speaker-separated adaptation and test cohorts, without personal recordings."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from backend.preprocessing import prepare_audio
from backend.detectors.multilingual import predict
from backend.detectors.dl import AASIST, predict_prepared
from backend.detectors.ml import load_detector, predict_features
from backend.features import extract_features
from backend.detectors.fusion import NAMES, load_config, combine

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'experiments/phase13'


def sources():
    d = pd.read_parquet(ROOT/'datasets/InTheWild/test-00000-of-00008.parquet')
    d['speaker'] = d.notes.map(lambda s:json.loads(s)['speaker'])
    names = sorted(d.speaker.unique())
    rng = np.random.default_rng(1313)
    rng.shuffle(names)
    for split, people, n in [('adapt',names[::2],80),('test',names[1::2],60)]:
        cohort = d[d.speaker.isin(people)].groupby('label').sample(n=n,random_state=1313)
        for row in cohort.sort_index().itertuples():
            yield 'wild',split,json.loads(row.notes)['utterance_id'],row.label,row.audio['bytes'],'trial.flac'
    la = ROOT/'datasets/ASVspoof2019_LA'
    for split, part in [('adapt','dev'),('test','eval')]:
        df = pd.read_csv(la/(part+'.csv')).groupby('target').sample(n=40,random_state=1313)
        for row in df.sort_index().itertuples():
            yield 'la',split,row.utterance_id,row.target,(la/row.path).read_bytes(),'trial.flac'


def main():
    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True)
    cache = OUT/'trials.jsonl'
    done = {json.loads(l)['id'] for l in cache.read_text().splitlines()} if cache.exists() else set()
    net = AASIST()
    models = [load_detector(n) for n in NAMES[:-1]]
    config = load_config()['methods']['stack']
    with cache.open('a') as stream:
        for i,(domain,split,key,y,data,name) in enumerate(sources()):
            if key in done:
                continue
            a = prepare_audio(data,name)
            row = dict(domain=domain,split=split,id=key,y=y,quality=a.report['quality']['status'])
            if row['quality']=='ok':
                feat = extract_features(a.samples)[None,:]
                scores = [predict_features(model,feat) for model in models]
                dl = predict_prepared(a,detector=net)
                raw = [float(s[0][0]) for s in scores]+[dl['raw_score']]
                probs = [float(s[1][0]) for s in scores]+[dl['synthetic_probability']]
                votes = [int(s[2][0]) for s in scores]+[int(dl['prediction']=='synthetic')]
                stack = int(combine([raw],[probs],config)[0][0]>=config['cutoff'])
                row.update(raw=raw,votes=votes,stack=stack,disagree=dl['segment_disagreement'],
                           aasist=[s['raw_score'] for s in dl['segments']],multi=predict(a)['windows'])
            print(json.dumps(row),file=stream,flush=True)
            if i%25==0:print(i,flush=True)


if __name__=='__main__':
    main()

