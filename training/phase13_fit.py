"""Fit on adaptation rows only. Evaluate once on separate speakers."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from backend.detectors.recording import vector, combine, FIELDS, CONFIG, ACOUSTIC
from backend.detectors.multilingual import SHA

OUT = Path(__file__).resolve().parents[1]/'experiments/phase13'


def train(rows):
    X = np.stack([r['x'] for r in rows])
    y = np.array([r['y'] for r in rows])
    domain = np.array([r['domain'] for r in rows])
    # Give both domains and both labels equal total weight.
    sample_weight = np.array([1/np.sum((domain==d)&(y==v))/4 for d,v in zip(domain,y)])
    mu, scale = X.mean(0), X.std(0).clip(.01)
    Z = (X-mu)/scale

    def objective(p):
        z = Z@p[:-1]+p[-1]
        return np.dot(sample_weight,np.logaddexp(0,z)-y*z) + .01*np.sum(p[:-1]**2)

    # A higher detector score must never reduce the combined score.
    fit = minimize(objective,np.zeros(4),bounds=[(0,None)]*3+[(None,None)])
    if not fit.success:
        raise RuntimeError(fit.message)
    w = fit.x[:-1]/scale
    return dict(fields=FIELDS,weights=w.tolist(),bias=float(fit.x[-1]-mu@w),
                dhwani_sha256=SHA,acoustic_sha256=hashlib.sha256(ACOUSTIC.read_bytes()).hexdigest())


def metrics(y,s):
    y,s=np.array(y),np.array(s)
    tn,fp,fn,tp=confusion_matrix(y,s>=.5,labels=[0,1]).ravel().tolist()
    return dict(n=len(y),tn=tn,fp=fp,fn=fn,tp=tp,
                balanced_accuracy=balanced_accuracy_score(y,s>=.5))


def main(evaluate=False):
    acoustic = json.loads((OUT/'acoustic_scores.json').read_text())
    lines = (OUT/'trials.jsonl').read_text().splitlines()
    rows = {r['id']:r for r in map(json.loads,lines)}
    assert len(rows)==len(lines)
    adapt = [r for r in rows.values() if r['split']=='adapt']
    assert len(adapt)==240
    for r in rows.values():
        if r.get('multi'):
            r['x']=vector(acoustic[r['id']],r['aasist'],r['multi'])
    usable = [r for r in adapt if 'x' in r]
    config = train(usable)
    print(config)
    if not evaluate:
        CONFIG.write_text(json.dumps(config,indent=2))
        return
    frozen = json.loads(CONFIG.read_text())
    if config != frozen:
        raise ValueError('Refitted weights differ from deployed configuration')
    assert len(rows)==440
    report={'adaptation_used':len(usable)}
    for domain in ('wild','la'):
        all_test = [r for r in rows.values() if r['split']=='test' and r['domain']==domain]
        trials = [r for r in all_test if 'x' in r]
        y = [r['y'] for r in trials]
        old = [r for r in trials if not r['disagree'] and all(k==r['stack'] for k in r['votes'])]
        scores = [combine(r['x'],config)['score'] for r in trials]
        unflagged = [(r,score) for r,score in zip(trials,scores)
            if not r['disagree'] and all(k==r['stack'] for k in r['votes'])
            and (score>=.5)==r['stack'] and not .35<=score<=.65
            and (r['x'][0]>=0)==r['stack'] and (r['x'][2]>=0)==r['stack']
            and len({w['score']>=.5 for w in r['multi']})==1]
        report[domain]=dict(total=len(all_test),quality_or_window_skip=len(all_test)-len(trials),
             review_recommended=len(trials)-len(unflagged),
             unflagged_errors=sum(int((score>=.5)!=r['y']) for r,score in unflagged),
             old_accepted=len(old),old_errors=sum(r['stack']!=r['y'] for r in old),
             old_stack=metrics(y,[r['stack'] for r in trials]),
             adapted_xgb=metrics(y,[float(r['x'][0]>=0) for r in trials]),
             dhwani=metrics(y,[float(r['x'][2]>=0) for r in trials]),
             recording=metrics(y,scores))
    print(json.dumps(report,indent=2))
    (OUT/'comparison.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    import sys
    main('--evaluate' in sys.argv)

