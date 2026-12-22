"""Obtain the full-window AASIST development scores only for fusion fitting."""
import json
import numpy as np
import torch
from backend.detectors.dl import AASIST, crop, spans
from training.phase15_data import OUT, sample, sources, tasks

def mean_score(net,x):
    chunks=[crop(x[a:b]) for a,b in spans(len(x))]
    return float(np.mean(np.concatenate([net.scores(np.stack(chunks[i:i+8])) for i in range(0,len(chunks),8)])))

def build():
    torch.set_num_threads(3)
    net=AASIST()
    pools=sources()
    labels=json.loads((OUT/'dev.json').read_text())
    results=[]
    for i,t in enumerate(tasks(pools,'dev')):
        x,meta=sample(pools,t)
        if meta!=labels[i]:
            raise ValueError('Development split changed')
        results.append(mean_score(net,x))
        if i%50==0:
            print(i,flush=True)
    np.save(OUT/'aasist.npy',np.array(results))

if __name__=='__main__':
    build()
