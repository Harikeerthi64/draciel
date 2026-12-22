import io
import json
import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from backend.detectors.fusion import NAMES, FILE, ROOT, combine, review_mask
from backend.evidence.collector import analyze, consolidate, IDS


def test_average_stack_and_review():
    raw = np.array([[1.,2.,3.,4.]])
    p = raw/5
    assert combine(raw,p,{'weights':[.25]*4})[0][0] == pytest.approx(.5)
    assert combine(raw,p,{'weights':[1]*4,'bias':-10})[1][0] == pytest.approx(.5)
    assert review_mask([[1]*4,[1,0,1,1],[0]*4],[1,1,1]).tolist()==[False,True,True]
    for bad in [np.ones((1,3)),p*10,p*np.nan]:
        with pytest.raises(ValueError):
            combine(raw,bad,{'weights':[.25]*4})


def test_disagreement():
    records = {IDS[n]:dict(model=n,raw_score=1,synthetic_probability=.8,raw_threshold=0,
                           prediction='synthetic',segment_disagreement=False) for n in NAMES}
    cfg = dict(selected='mean',methods={'mean':dict(weights=[.25]*4,cutoff=.5)})
    assert consolidate(records,cfg)['classification']=='synthetic'
    records['E07']['segment_disagreement']=True
    assert consolidate(records,cfg)['review_reasons']==['segment_conflict']
    records['E07']['segment_disagreement']=False
    records['E04'].update(raw_score=-1,prediction='genuine',synthetic_probability=.1)
    assert consolidate(records,cfg)['classification']=='inconclusive'
    assert records['E10']['conflicting']==['E04']
    records['E04']['prediction']='synthetic'
    with pytest.raises(ValueError):
        consolidate(records,cfg)


def test_silence_abstention():
    f=io.BytesIO()
    sf.write(f,np.zeros(16000),16000,format='WAV')
    report=analyze(f.getvalue(),'silent.wav')
    assert report['assessment']['classification']=='insufficient_quality'
    assert 'E11' not in report['evidence']


@pytest.mark.skipif(not FILE.exists(),reason='Run Phase 7 first')
def test_score_parity():
    row=pd.read_csv(ROOT/'experiments/phase7/predictions.csv',nrows=1).iloc[0]
    path=ROOT/'datasets/ASVspoof2019_LA/LA/ASVspoof2019_LA_eval/flac'/(row.utterance_id+'.flac')
    package=analyze(path)
    json.dumps(package,allow_nan=False)
    e=package['evidence']
    for k,m in e['E11']['methods'].items():
        assert m['synthetic_probability']==pytest.approx(row[k+'_p'],abs=.001)
        assert int(m['prediction']=='synthetic')==row[k+'_decision']
    assert len(e['E08'])==890 and len(e['E09']['top'])==10
