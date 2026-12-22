"""Physical playback scoring, integrity, and end-to-end regression checks."""
from copy import deepcopy
import json
import pytest
from backend.detectors import playback
from backend.evidence.collector import analyze
from backend.agents.tools import cross_check
from training.phase16_data import MANIFEST,DATA
from training.phase16_fit import verify


def test_no_reused_source_or_hardware():
    rows=json.loads(MANIFEST.read_text())
    verify(rows)
    assert len(rows)==1728
    assert len({r['language'] for r in rows})==6
    for key in ('mic','speaker','source','sha256'):
        a=next(r.copy() for r in rows if r['split']=='train')
        a[key]=rows[0][key]
        with pytest.raises(ValueError):
            verify([a,rows[0]])


def test_weighting_and_validation():
    rows=[dict(start=0,end=48000,speech=16000,margins=[20,-2]),
          dict(start=48000,end=96000,speech=48000,margins=[-2,2])]
    spans=[(0,48000,16000),(48000,96000,48000)]
    cfg=dict(fields=playback.FIELDS,weights=[1,1],bias=0)
    result=playback.combine(rows,spans,cfg)
    assert result['phase16']['inputs']==dict(replay_xgb=0,replay_linear=1)
    assert result['prediction']=='synthetic'
    with pytest.raises(ValueError):
        playback.combine(rows,spans[::-1],cfg)
    with pytest.raises(ValueError):
        playback.combine(rows,spans,dict(cfg,weights=[-1,2]))
    rows[0]['margins'][1]=float('nan')
    with pytest.raises(ValueError):
        playback.combine(rows,spans,cfg)


@pytest.mark.skipif(not (playback.DIR/'fusion.json').exists(),reason='Requires ReplayDF weights')
def test_phase16_case_and_tamper():
    import torch
    torch.set_num_threads(3)
    scores=json.loads((playback.DIR.parents[1]/'experiments/phase16/scores.json').read_text())
    row=next(r for r in scores if r['uid']=='7a138d4031ea' and 'score' in r)
    source=DATA/'audio'/(row['sha256']+'.wav')
    if not source.exists():
        pytest.skip('Requires the held-out speech fixture')
    package=analyze(source,use_phase16=True)
    e=package['evidence']['E12']
    assert e['score']==pytest.approx(row['score'])
    assert cross_check(package)['recording_prediction']==row['prediction']
    assert 'physical_playback_review' in e['review_reasons']
    bad=deepcopy(package)
    bad['evidence']['E12']['phase16']['windows'][0]['speech']+=1
    with pytest.raises(ValueError):
        cross_check(bad)
