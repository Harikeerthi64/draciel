"""Frozen paired comparison. No tuning or personal recordings in this evaluation."""
import json
import numpy as np
from backend.detectors import paired
from training.phase15_data import OUT
from training.phase15_fit import check_split


def metrics(rows, key):
    tp=tn=fp=fn=skips=0
    for r in rows:
        score=r.get(key)
        if score is None:
            skips+=1
        elif r['y']:
            if score>=.5:
                tp+=1
            else:
                fn+=1
        elif score>=.5:
            fp+=1
        else:
            tn+=1
    real=tn+fp
    fake=tp+fn
    return dict(tp=tp,tn=tn,fp=fp,fn=fn,skips=skips,correct=tp+tn,total=len(rows),
                balanced_accuracy=(tn/real+tp/fake)/2 if real and fake else None)


def gate(stats):
    for name in ('all','playback'):
        a,b=stats[name]['baseline'],stats[name]['candidate']
        if (a['skips'] or b['skips'] or a['balanced_accuracy'] is None or
            b['balanced_accuracy']<=a['balanced_accuracy'] or b['fp']>a['fp'] or b['fn']>=a['fn']):
            return False
    return True


def main(second=False):
    folder=OUT/'second' if second else OUT
    revision=2 if second else 1
    tests=list(map(json.loads,(folder/'baseline.jsonl').read_text().splitlines()))
    if len(tests)!=100:
        raise ValueError('Expected 100 trials, got '+str(len(tests)))
    cohort=[row['meta'] for row in tests]
    if second:
        check_split(json.loads((folder/'telugu.json').read_text()),cohort)
        check_split(json.loads((OUT/'scores.json').read_text()),cohort)
    for split in ('train','dev','tts'):
        check_split(json.loads((OUT/(split+'.json')).read_text()),cohort)
    results=[]
    for t in tests:
        row=dict(t['meta'])
        if 'baseline' in t:
            row['baseline']=t['baseline']
            if t['call'] or not paired.eligible(row['seconds']):
                row['candidate']=row['baseline']
            else:
                result=paired.predict(np.array([t['x']],dtype=np.float32),t['deep'],revision)
                row['candidate']=result['score']
                row['inputs']=result['phase15']['inputs']
        results.append(row)
    groups={'all':results,'direct':[r for r in results if not r['play']],
            'playback':[r for r in results if r['play']]}
    for domain in ('la','wild','telugu','mlaad'):
        for mode in ('all','playback','direct'):
            groups[domain+'_'+mode]=[r for r in groups[mode] if r['domain']==domain]
    stats={name:{k:metrics(rows,k) for k in ('baseline','candidate')} for name,rows in groups.items()}
    stats['gate_passed']=gate(stats)
    stats['fusion_sha256']=paired.fingerprint(paired.directory(revision)/'fusion.json')
    (folder/'scores.json').write_text(json.dumps(results,indent=2))
    (folder/'comparison.json').write_text(json.dumps(stats,indent=2))
    for name in ('all','playback','direct','la_all','wild_all','mlaad_all','telugu_all','gate_passed'):
        print(name,stats[name])


if __name__=='__main__':
    import sys
    main('--second' in sys.argv)
