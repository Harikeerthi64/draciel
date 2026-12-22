"""Summarize paired Phase 13 and 14 scores without changing the trained models."""
import json
from backend.detectors.room import fuse
from training.phase13_fit import metrics
from training.phase14_room import OUT


def summarize():
    rows = list(map(json.loads, (OUT/'simulation.jsonl').read_text().splitlines()))
    if [row['i'] for row in rows] != list(range(64)):
        raise ValueError('Expected all 64 trials')
    result = {}
    for name, group in [('all',rows), ('playback',[r for r in rows if r['play']]),
                        ('direct',[r for r in rows if not r['play']]), ('last24',rows[40:])]:
        valid = [r for r in group if 'score' in r]
        y = [r['y'] for r in valid]
        old = [r['score'] for r in valid]
        new = [r['score'] if r['call'] else fuse(r['score'],r['inputs']['adapted_xgboost'],
                                                 r['stack'],r['room'])['score'] for r in valid]
        result[name] = dict(skips=len(group)-len(valid),phase13=metrics(y,old),phase14=metrics(y,new))
    print(result)
    (OUT/'fusion.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    summarize()
