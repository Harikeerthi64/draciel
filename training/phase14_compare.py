"""Compare recording decisions on separate simulated test mixtures."""
import json
from io import BytesIO
import soundfile as sf
import torch
from backend.detectors.dl import AASIST
from backend.evidence.collector import analyze
from training.phase14_room import OUT, load_sources, signal
from xgboost import XGBClassifier
from backend.features import FEATURE_NAMES
from training.phase14_room import MODEL
import numpy as np


def main():
    torch.set_num_threads(3)
    detector = AASIST()
    pools = load_sources()
    model = XGBClassifier(n_jobs=2)
    model.load_model(MODEL/'room.json')
    with (OUT/'simulation.jsonl').open('w') as f:
        for i in range(64):
            y, domain, play = i%2, ('wild','la')[(i//2)%2], (i//4)%2==0
            x = signal(pools, ('test',domain,y,play,150000+i))
            buf = BytesIO()
            sf.write(buf,x,16000,format='WAV')
            e = analyze(buf.getvalue(),'sample.wav',detector=detector,use_room=False)['evidence']
            row = dict(i=i,y=y,domain=domain,play=play)
            if 'E12' in e:
                c=e['E12']
                X=np.array([[e['E08'][k] for k in FEATURE_NAMES]],dtype=np.float32)
                row.update(score=c['score'],call='call' in c,inputs=c['inputs'],
                           room=float(model.predict(X,output_margin=True)[0]),
                           stack=e['E11']['methods']['stack']['prediction'])
            print(json.dumps(row),file=f,flush=True)


if __name__=='__main__':
    main()
