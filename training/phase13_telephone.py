"""Compare acoustic classifiers on simulated telephone channels, no personal files."""
import json
from io import BytesIO
import soundfile as sf
from scipy.signal import resample_poly
import numpy as np
from xgboost import XGBClassifier
from backend.features import extract_features
from backend.detectors.telephone import bandwidth, features
from training.phase13_acoustic import OUT, ROOT, build, fit
from training.phase13_fit import metrics

def narrow(x,seed,augmented):
    rng=np.random.default_rng(seed)
    if augmented:
        x=x+rng.normal(size=len(x)).astype('f')*np.std(x)*10**(-rng.uniform(12,32)/20)
    y=resample_poly(x,1,2)
    buf=BytesIO()
    sf.write(buf,y,8000,format='WAV',subtype='ULAW' if augmented else 'PCM_16')
    return resample_poly(sf.read(BytesIO(buf.getvalue()),dtype='float32')[0],2,1)


def example(item):
    key,data,y,seed=item
    x,rate=sf.read(BytesIO(data),dtype='float32')
    assert rate==16000
    a=narrow(x,seed,False)
    b=narrow(x,seed,True)
    if key in held:
        controls[key]=(extract_features(b),bandwidth(b)['narrow'])
    return key,y,features(a),features(b)


if __name__=='__main__':
    held={r['id']:r for r in map(json.loads,(OUT/'trials.jsonl').read_text().splitlines()) if r['split']=='test'}
    controls={}
    build(example,'telephone')
    model=fit('telephone')
    ref=XGBClassifier(n_jobs=2)
    ref.load_model(ROOT/'models/phase13/acoustic.json')
    f=np.load(OUT/'telephone.npz')
    summary={}
    for domain in ('wild','la'):
        idx=[i for i,k in enumerate(f['ids']) if k in held and held[k]['domain']==domain]
        assert not f['mask'][idx].any()
        y=f['y'][idx]
        x=[controls[k][0] for k in f['ids'][idx]]
        summary[domain]=dict(narrow_routed=sum(controls[k][1] for k in f['ids'][idx]),
            reference=metrics(y,ref.predict(np.stack(x))),telephone=metrics(y,model.predict(f['aug'][idx])))
    print(summary)
    (OUT/'telephone_test.json').write_text(json.dumps(summary,indent=2))

