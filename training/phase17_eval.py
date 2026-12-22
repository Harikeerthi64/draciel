"""Compare automatic and known-channel decisions on speech outside selector training."""
from io import BytesIO
import json
import numpy as np
import soundfile as sf
import torch
from backend.detectors import environment,playback,telephone
from backend.evidence.collector import analyze
from backend.detectors.dl import AASIST
from backend.preprocessing import prepare_audio
from training.phase17_fit import ROOT,OUT,DATA
from training.phase15_second import trials


def evaluate():
    torch.set_num_threads(3)
    net=AASIST()
    rows=[]
    # Use stored Phase 16 measurements for all quality-eligible real replay samples.
    prior=json.loads((ROOT/'experiments/phase16/scores.json').read_text())
    prior=[r for r in prior if 'score' in r]
    cfg,model=environment.load()
    from training.phase17_windows import physical,scores
    probs=scores(model,*physical('test'))
    bands=json.loads((OUT/'test.json').read_text())
    for row,p,band in zip(prior,probs,bands,strict=True):
        assert row['sha256']==band['sha256']
        b=band['band']
        method,_=environment.choose(row['seconds'],b['high_fraction'],b['edge_fraction'],p,cfg['cutoff'])
        rows.append(dict(domain='physical',route=method,y=row['y'],manual=row['score'],id=row['sha256']))
    # Matching routes reuse the verified Phase 16 result. Run every fallback.
    for y in (0,1):
        subset=[r for r in rows if r['y']==y]
        for r in subset:
            if r['route']=='playback':
                r['auto']=r['manual']
                continue
            e=analyze(DATA/'audio'/(r['id']+'.wav'),detector=net,automatic=True)['evidence']['E12']
            assert e['environment']['method']==r['route']
            r['auto']=e['score']
        print('Physical',y,flush=True)
    cache=list(map(json.loads,(ROOT/'experiments/phase15/second/baseline.jsonl').read_text().splitlines()))
    for (x,m),base in zip(trials(),cache,strict=True):
        if m['play']:
            continue
        assert base['meta']==m
        buf=BytesIO()
        sf.write(buf,x,16000,format='WAV')
        a=prepare_audio(buf.getvalue(),'sample.wav')
        b=telephone.bandwidth(a.samples)
        env=environment.measure(a,b)
        method=env['method']
        score=base['baseline']
        if method=='playback':
            scored=playback.measure(a)
            spans=[(w['start'],w['end'],w['speech']) for w in scored]
            score=playback.combine(scored,spans,playback.load()[0])['score']
        if method=='call':
            assert base['call']
        rows.append(dict(domain='direct',source=m['domain'],route=method,y=m['y'],manual=base['baseline'],auto=score))
    (OUT/'trials.json').write_text(json.dumps(rows,indent=2))
    stats={}
    for domain,correct in [('direct','standard'),('physical','playback')]:
        g=[r for r in rows if r['domain']==domain]
        scored=[r for r in g if 'auto' in r]
        stats[domain]=dict(n=len(g),matched=sum(r['route']==correct for r in g),classified=len(scored),
                           **{k:sum((r[k]>=.5)==r['y'] for r in scored) for k in ('manual','auto')})
    (OUT/'summary.json').write_text(json.dumps(stats,indent=2))
    print(stats)


if __name__=='__main__':
    evaluate()
