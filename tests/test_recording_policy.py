"""Regression tests for Phase 13 scoring, review and report validation."""
from copy import deepcopy
import numpy as np
import pytest

from backend.agents.workflow import risk_assessment, investigate
from backend.detectors import multilingual, recording
from backend.evidence.collector import analyze
from backend.forensic.assessment import assess
from backend.generative_ai import explanation as gen


def test_windows_and_weighting():
    spans = list(multilingual.intervals(128000, [(0,128000)]))
    assert spans[0][0]==0 and spans[-1][1]==128000
    assert len(spans)==3 and all(a[1]>=b[0] for a,b in zip(spans,spans[1:]))
    assert list(multilingual.intervals(48000,[(0,3000)]))==[]
    windows = [dict(score=.9,speech=24000),dict(score=.1,speech=8000)]
    x = recording.vector(2.,[-3.,5.],windows)
    assert x == pytest.approx([2.,1.,np.log(9)/2])
    for bad in [np.inf,np.nan,-1.,1.01]:
        with pytest.raises(ValueError):
            recording.vector(2.,[1.],[dict(score=bad,speech=8000)])


@pytest.mark.parametrize('prediction', ['genuine','synthetic'])
def test_review_preserves_estimate_only_after_replay(prediction):
    state=dict(analysis=dict(status='ok'),validation=dict(status='verified',
        recording_prediction=prediction,reasons=['model_conflict'],refs=['E12']))
    for replay in ['changed','source_unavailable','reproduced']:
        state['replay']=dict(status=replay)
        d=risk_assessment(state)['decision']
        assert d['status']=='review'
        assert d['classification']==('likely_'+prediction if replay=='reproduced' else 'inconclusive')
    state['validation']['reasons']=[]
    d=risk_assessment(state)['decision']
    assert d['status']=='assessed' and d['classification']=='likely_'+prediction


@pytest.mark.skipif(not recording.CONFIG.is_file(),reason='Requires Phase 13 model files')
def test_full_case_and_tamper_detection(monkeypatch):
    source=recording.DIR.parents[1]/'experiments/phase8/controlled_mixture.wav'
    if not source.exists():
        pytest.skip('Requires the Phase 8 controlled fixture')
    p=analyze(source)
    a=investigate(p,source=source)
    assert a['policy']=='voice-risk-v2' and a['replay']['status']=='reproduced'
    assert a['decision']['status']=='review'
    r=assess(p,a,source=source)
    monkeypatch.setattr(gen.ollama,'identify',lambda: (_ for _ in ()).throw(ConnectionError()))
    result=gen.explain(r)
    assert result['classification']==a['decision']['classification']
    assert 'E12' in result['prose_refs'] and result['review_required']
    gen.schema_text({k:result[k] for k in ('summary','technical')},gen.facts_from(r)[0])
    bad=deepcopy(p)
    bad['evidence']['E12']['score']+=.3
    with pytest.raises(ValueError):
        assess(bad,a)



def test_bandwidth_routing_requires_both_duration_and_spectrum():
    from backend.detectors import telephone
    signal=np.arange(16*16000,dtype=float)/16000
    low=np.sin(2*np.pi*3300*signal).astype('float32')
    assert telephone.measure(low[:80000]) is None
    assert telephone.measure(low+np.sin(2*np.pi*6500*signal).astype('float32')) is None
    narrow=telephone.measure(low)
    assert narrow['narrow'] and len(narrow['features'])==890
    assert not telephone.eligible(80,0,.1)
    assert not telephone.eligible(20,.01,.1)
    with pytest.raises(ValueError):
        telephone.validate(dict(narrow,high_fraction=.1),16)


def test_phone_channel_by_itself_does_not_determine_class():
    assert recording.call_result(-2)['prediction']=='genuine'
    assert recording.call_result(2)['prediction']=='synthetic'
    with pytest.raises(ValueError):
        recording.call_result(float('nan'))
