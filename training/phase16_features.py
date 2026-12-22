"""Run the application quality gate and extract real replay features. No simulation."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
from threadpoolctl import threadpool_limits
from backend.detectors.playback import crops,sha
from backend.preprocessing import prepare_audio
from training.phase16_data import MANIFEST,DATA,OUT


def process(r):
    path=DATA/'audio'/(r['sha256']+'.wav')
    if sha(path)!=r['sha256']:
        raise ValueError('Invalid audio hash')
    a=prepare_audio(path)
    q=a.report['quality']
    spans,features=crops(a) if q['status']=='ok' else ([],[])
    return dict(**r,seconds=a.report['original']['duration_seconds'],flags=q['flags'],spans=spans),features


def main():
    rows=json.loads(MANIFEST.read_text())
    OUT.mkdir(exist_ok=True,parents=True)
    for split in ('test','dev','train'):
        group=[r for r in rows if r['split']==split]
        if not all((DATA/'audio'/(r['sha256']+'.wav')).exists() for r in group):
            raise FileNotFoundError('Incomplete ReplayDF files for '+split)
        with threadpool_limits(limits=1),ThreadPoolExecutor(4) as ex:
            result=list(ex.map(process,group))
        meta=[r for r,X in result]
        x=np.vstack([X for r,X in result if len(X)])
        np.save(OUT/(split+'.npy'),x)
        (OUT/(split+'.json')).write_text(json.dumps(meta))
        print(split,len(meta),sum(bool(m['spans']) for m in meta),len(x),flush=True)


if __name__=='__main__':
    main()
