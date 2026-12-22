"""Phase 17 channel selection and compatibility with previous cases."""
import pytest
from backend.detectors import environment as env


@pytest.mark.parametrize('seconds,high,edge,score,expected',[
    (30,.00001,.02,.99,'call'),(10,.00001,.02,.99,'standard'),
    (30,.03,.01,.9,'playback'),(30,.03,.01,.74,'playback'),
    (30,.03,.01,.3,'standard'),(2,.03,.01,.99,'standard')])
def test_selection(seconds,high,edge,score,expected):
    assert env.choose(seconds,high,edge,score,.74)[0]==expected


def test_bad_inputs():
    with pytest.raises(ValueError):
        env.choose(5,float('nan'),.02,.9,.74)


def test_evidence_consistency(monkeypatch):
    monkeypatch.setattr(env,'load',lambda:({'cutoff':.74,'sha256':'mock'},None))
    band=dict(high_fraction=.05,edge_fraction=.04)
    result=env.route([.8,.9],6,band)
    current=dict(windows=[{},{}],review_reasons=[])
    with pytest.raises(ValueError):
        env.validate(6,result,current)
    current['phase16']={}
    env.validate(6,result,current)
    assert current['environment']['method']=='playback'
    assert current['environment']['playback_score']==pytest.approx(.85)
    assert 'automatic_environment_review' in current['review_reasons']
    with pytest.raises(ValueError):
        env.validate(6,dict(result,window_scores=[.9]),current)
