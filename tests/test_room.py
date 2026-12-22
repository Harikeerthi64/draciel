import pytest
from backend.detectors.room import fuse


@pytest.mark.parametrize('sign,label', [(1,'synthetic'),(-1,'genuine')])
def test_room_blend_works_both_directions(sign,label):
    r = fuse(.5-sign*.12, -sign, label, sign*3)
    assert r['room']['branch']=='room_blend'
    assert r['prediction']==label


@pytest.mark.parametrize('sign,label', [(1,'synthetic'),(-1,'genuine')])
def test_borderline_requires_corroboration(sign,label):
    base = .5-sign*.06
    r = fuse(base,sign,label,-sign)
    assert r['room']['branch']=='acoustic_blend'
    assert r['prediction']==label
    assert fuse(base,-sign,label,-sign)['score']==base
    assert fuse(.2,sign,label,-sign)['score']==.2


def test_invalid_scores():
    for bad in [float('nan'),float('inf')]:
        with pytest.raises(ValueError):
            fuse(.4,1,'genuine',bad)
