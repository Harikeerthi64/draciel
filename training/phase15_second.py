"""Separate follow-up cohort with disjoint sample and engine lists."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
import tarfile

import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from training.phase15_data import OUT,extract_features,sample,sources
from training.phase15_external import make,decode,DATA

FOLDER=OUT/'second'
RESERVED={61,79,81,134,151,152}
EXCLUDE={39,407,425,445,484,531,26,274,103,1041}


def telugu_pairs(test):
    audio=[]
    name='fleurs-test.tar.gz' if test else 'fleurs-te.tar.gz'
    with tarfile.open(DATA/name,'r:gz') as stream:
        for m in stream:
            if m.name.endswith('.wav'):
                audio.append((m.name,decode(BytesIO(stream.extractfile(m).read()))))
    if not test:
        audio=audio[72:]
    groups=defaultdict(list)
    filename='indic-test.parquet' if test else 'indic-te.parquet'
    for batch in pq.ParquetFile(DATA/filename).iter_batches(batch_size=32):
        for i,row in enumerate(batch.to_pylist()):
            k=int(row['Target Speaker ID'])
            if k not in EXCLUDE and (k in RESERVED)==test:
                uid=f"{row['Source Speaker_ID']}/{k}/{row['Source Reference Audio']}"
                groups[k].append((uid,decode(BytesIO(row['audio']['bytes']))))
    speakers=sorted(k for k,g in groups.items() if len(g)>=8)
    if test and set(speakers)!=RESERVED:
        raise ValueError('Missing reserved target')
    for i in range(6 if test else 120):
        k=speakers[i%len(speakers)]
        seed=i+(280000 if test else 280100)
        seconds=14 if test else 12+i%25
        for y,pool in enumerate([audio,groups[k]]):
            sel=np.random.default_rng(seed).permutation(len(pool))[:12]
            if not y and test:
                sel=range(12*i,12*i+12)
            clips=[pool[idx] for idx in sel]
            for play in ([False,True] if test else [i%3!=0]):
                x=make([a for _,a in clips],seconds,seed,play,test)
                yield x,dict(domain='telugu',speaker=str(k) if y else filename+str(i),
                    attack='freevc24' if y else 'human',y=y,play=play,seed=seed,
                    ids=[uid for uid,_ in clips],seconds=seconds,split='test' if test else 'train')


def new_generators():
    folder=DATA/'mlaad'
    engines=defaultdict(list)
    for row in json.loads((folder/'extra.json').read_text(encoding='utf-8-sig')):
        engine=row['rfilename'].split('/')[2]
        engines[engine].append(row['lfs']['sha256'])
    assert len(engines)==6
    for j,(engine,ids) in enumerate(sorted(engines.items())):
        clips=[decode(folder/(engine+'-'+uid+'.wav')) for uid in ids]
        for play in (False,True):
            yield make(clips,14,270000+j,play,True),dict(domain='mlaad',speaker=engine,
                 attack=engine,y=1,play=play,ids=ids,seconds=14,split='test')


def trials():
    first=json.loads((OUT/'scores.json').read_text())
    pools=sources()
    for d,n in [('la',10),('wild',6)]:
        prior={r['speaker'] for r in first if r['domain']==d}
        names=sorted(s for a,b,s,y in pools if a=='test' and b==d and not y and s not in prior)
        np.random.default_rng(1521).shuffle(names)
        for i,s in enumerate(names[:n]):
            for y in (0,1):
                for play in (False,True):
                    yield sample(pools,('test',d,s,y,260000+i,14,play,10+i))
    del pools
    yield from new_generators()
    yield from telugu_pairs(True)


def train_data():
    FOLDER.mkdir(exist_ok=True)
    rows=list(telugu_pairs(False))
    with threadpool_limits(limits=1), ThreadPoolExecutor(4) as executor:
        X=list(executor.map(extract_features,[x for x,m in rows]))
    np.save(FOLDER/'telugu.npy',np.stack(X))
    (FOLDER/'telugu.json').write_text(json.dumps([m for x,m in rows]))


if __name__=='__main__':
    from training.phase15_trials import build
    train_data()
    build(trials,FOLDER)
