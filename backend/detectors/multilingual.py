"""Pinned Dhwani ONNX inference. Model outputs are uncalibrated scores."""
import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.special import softmax

MODEL = Path(__file__).resolve().parents[2]/'models/dhwani/best_model.onnx'
SHA = 'd1c232bf4d7990526804b375c15804c0ee4e9b566478b908c5a57431491b7342'
RATE = 16000
WIDTH = 3*RATE


@lru_cache(maxsize=1)
def session():
    with MODEL.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != SHA:
            raise ValueError('Dhwani model checksum mismatch')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    return ort.InferenceSession(str(MODEL), options, providers=['CPUExecutionProvider'])


def intervals(size, regions):
    # Even coverage including the end, without an almost-duplicate final crop.
    n = (size + WIDTH - 1)//WIDTH
    for start in np.linspace(0, max(0,size-WIDTH), n, dtype=int).tolist():
        end = min(size, start+WIDTH)
        speech = sum(max(0,min(end,b)-max(start,a)) for a,b in regions)
        if speech >= RATE//4:
            yield start,end,speech


def score(x):
    y = np.pad(x, (0,WIDTH-len(x)))
    y = ((y-y.mean()) / np.sqrt(y.var()+1e-5)).astype('float32')[None,:]
    net = session()
    logits = net.run(None,{net.get_inputs()[0].name:y})[0]
    if logits.shape != (1,2) or not np.isfinite(logits).all():
        raise ValueError('Unexpected Dhwani output')
    return float(softmax(logits.astype(float)[0])[1])


def predict(audio):
    spans = intervals(len(audio.samples),audio.report['speech_regions'])
    return dict(model='Dhwani',sha256=SHA,windows=[
        dict(start=a,end=b,speech=n,score=score(audio.samples[a:b])) for a,b,n in spans])

