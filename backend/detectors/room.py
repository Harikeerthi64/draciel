"""Experimental long-utterance fusion. Playback itself is not a class label."""
import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import expit
from .xgb_loader import load_xgb_model

PATH = Path(__file__).resolve().parents[2] / 'models/phase14/room.json'
SHA = '3fa2d60b111608af02c92228903a72c7cd5f21176fcf37b95dc7340d404672fe'


@lru_cache(maxsize=1)
def load():
    if hashlib.sha256(PATH.read_bytes()).hexdigest() != SHA:
        raise ValueError('Room model checksum mismatch')
    return load_xgb_model(PATH, n_jobs=2)


def fuse(base, acoustic, stack, margin):
    if not np.isfinite([base, acoustic, margin]).all() or not 0 <= base <= 1:
        raise ValueError('Invalid room fusion input')
    room = float(expit(margin))
    # Keep the original score unless the specialist has a large margin or
    # the existing borderline decision has corroborating acoustic evidence.
    branch, score = 'original', base
    if room <= .10 or room >= .90:
        branch, score = 'room_blend', (base + room)/2
    elif .35 <= base <= .65 and (acoustic >= 0) == (stack == 'synthetic'):
        branch, score = 'acoustic_blend', (base + float(expit(acoustic)))/2
    return dict(score=score, prediction='synthetic' if score >= .5 else 'genuine',
                room=dict(version=1, sha256=SHA, margin=margin, score=room,
                          base_score=base, branch=branch))
