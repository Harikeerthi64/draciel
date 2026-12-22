"""Regression checks independent of the installed weights."""
from copy import deepcopy
import numpy as np
import pytest
from backend.detectors import paired
from training.phase15_evaluate import metrics,gate
from training.phase15_fit import check_split,learn


def test_fusion_is_monotone_and_uses_heldout_fit():
    x=np.array([[-1,0,1],[0,-1,1],[2,1,-1],[1,2,-1]],float)
    w,b=learn(x,np.array([0,0,1,1]))
    config=dict(fields=paired.FIELDS,weights=w,bias=b)
    assert min(w)>=0 and w[2]==pytest.approx(0)
    assert paired.calculate(x[0],config)<.5<paired.calculate(x[3],config)
    for idx in range(3):
        assert paired.calculate(x[0]+np.eye(3)[idx],config)>=paired.calculate(x[0],config)


@pytest.mark.parametrize('bad',[np.inf,np.nan,-1])
def test_invalid_weights(bad):
    with pytest.raises(ValueError):
        paired.calculate([1,1,1],dict(fields=paired.FIELDS,weights=[1,bad,1],bias=0))


def test_independent_splits():
    a=[dict(domain='la',speaker='one',ids=['a'])]
    for s,uid in [('two','a'),('one','b')]:
        with pytest.raises(ValueError):
            check_split(a,[dict(domain='la',speaker=s,ids=[uid])])
    check_split(a,[dict(domain='la',speaker='two',ids=['b'])])


def test_deployment_requires_playback_gain_without_extra_false_alarms():
    rows=[dict(y=y,old=a,new=b) for y,a,b in [(0,.3,.2),(1,.2,.8),(1,.7,.8)]]
    m=dict(baseline=metrics(rows,'old'),candidate=metrics(rows,'new'))
    stats=dict(all=m,playback=deepcopy(m))
    assert gate(stats)
    stats['playback']['candidate']['fp']=1
    assert not gate(stats)
    assert metrics([dict(y=0)],'new')['skips']==1


def test_boundary_and_integrity(tmp_path,monkeypatch):
    assert all(paired.eligible(d) for d in (12,14,40))
    assert not any(paired.eligible(d) for d in (11.99,40.01))
    monkeypatch.setattr(paired,'DIR',tmp_path)
    monkeypatch.setattr(paired,'ACTIVE',tmp_path/'approved.sha256')
    assert not paired.enabled()
    paired.ACTIVE.write_text('stale')
    (tmp_path/'fusion.json').write_text('{}')
    with pytest.raises(ValueError):
        paired.enabled()

@pytest.mark.parametrize('revision',[1,2])
def test_frozen_detectors_and_reconstruction(revision):
    if not (paired.directory(revision)/'fusion.json').exists():
        pytest.skip('Requires fitted model')
    from backend.detectors import recording
    X=np.zeros((1,len(paired.FEATURE_NAMES)),dtype=np.float32)
    records={'E01':{'duration_seconds':12},'E03':{'speech_regions_samples':[(0,192000)]},
             'E07':{'segments':[{'raw_score':1.25}]},
             'E11':{'selected':'stack','methods':{'stack':{'prediction':'genuine'}}}}
    windows=[dict(start=i,end=i+48000,speech=48000,score=.3) for i in range(0,192000,48000)]
    old=recording.reconstruct(records,X,windows,use_room=True)
    assert 'room' in old and 'phase15' not in old
    r=recording.reconstruct(records,X,windows,use_phase15=revision,use_room=True)
    assert 'room' not in r and 'experimental_paired_fusion' in r['review_reasons']
    assert r['phase15']['config'].get('revision',1)==revision
    assert paired.predict(X,1.25,revision)['score']==pytest.approx(r['score'])
    with pytest.raises(ValueError):
        paired.predict(X,np.inf,revision)
