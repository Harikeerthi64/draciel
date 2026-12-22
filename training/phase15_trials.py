"""Cache the unchanged Phase 14 baseline before comparing candidate weights."""
from io import BytesIO
import json
import numpy as np
import soundfile as sf
import torch
from backend.detectors.dl import AASIST
from backend.evidence.collector import analyze
from backend.features import FEATURE_NAMES
from training.phase15_data import OUT,sources,tasks,sample
from training.phase15_external import tts,telugu


def trials():
    pools=sources()
    for task in tasks(pools,'test'):
        yield sample(pools,task)
    del pools
    yield from tts(True)
    yield from telugu()


def build(trial_fn=trials,folder=OUT):
    torch.set_num_threads(3)
    net=AASIST()
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/'baseline.jsonl'
    done=path.read_text().splitlines() if path.exists() else []
    with path.open('a') as f:
        for i,(x,m) in enumerate(trial_fn()):
            if i<len(done):
                if json.loads(done[i])['meta']!=m:
                    raise ValueError('Cache mismatch')
                continue
            stream=BytesIO()
            sf.write(stream,x,16000,format='WAV')
            e=analyze(stream.getvalue(),'sample.wav',detector=net,use_room=True,
                      use_phase15=False)['evidence']
            r=dict(meta=m,quality=e['E02']['status'])
            if 'E12' in e:
                c=e['E12']
                r.update(x=[e['E08'][k] for k in FEATURE_NAMES],deep=c['inputs']['aasist_mean'],
                         baseline=c['score'],call='call' in c)
            print(json.dumps(r),file=f,flush=True)
            if i%8==0:
                print(i,flush=True)


if __name__=='__main__':
    build()
