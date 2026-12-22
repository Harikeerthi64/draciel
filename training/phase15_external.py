"""Additional TTS training with six reserved engines and Telugu external checks."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from math import gcd
import tarfile
import numpy as np
import pyarrow.parquet as pq
from scipy.signal import resample_poly
import soundfile as sf
from threadpoolctl import threadpool_limits
from training.phase15_data import ROOT, OUT, playback, extract_features

DATA=ROOT/'datasets/phase15'
HELD={'Edge-TTS','Chatterbox','f5-tts','kokoro','DeepGram','facebook_mms-tts-eng'}


def decode(src):
    x,rate=sf.read(src,dtype='float32')
    if x.ndim==2:
        x=x.mean(axis=1)
    k=gcd(rate,16000)
    return resample_poly(x,16000//k,rate//k)


def make(clips, seconds, seed, play, test):
    x=np.concatenate(clips)[:seconds*16000]
    assert len(x)>=12*16000
    x*=np.random.default_rng(seed).uniform(.025,.11)/max(x.std(),1e-6)
    if play:
        x=playback(x,seed+2,test)
    return (x/max(1.,abs(x).max())).astype('float32')


def tts(test):
    folder=DATA/'mlaad'
    engines=defaultdict(list)
    for row in json.loads((folder/'manifest.json').read_text(encoding='utf-8-sig')):
        engine=row['rfilename'].split('/')[2]
        if (engine in HELD)==test:
            engines[engine].append(row['lfs']['sha256'])
    assert len(engines)==(6 if test else 10)
    for j,(engine,ids) in enumerate(sorted(engines.items())):
        audios=[decode(folder/(engine+'-'+h+'.wav')) for h in ids]
        for i in range(1 if test else 12):
            seed=170000+j*100+i
            order=np.random.default_rng(seed).permutation(len(ids))
            for play in ([False,True] if test else [i%3!=0]):
                seconds=14 if test else 14+i*2
                x=make([audios[k] for k in order],seconds,seed,play,test)
                yield x,dict(domain='mlaad',speaker=engine,attack=engine,y=1,play=play,
                             seed=seed,ids=ids,seconds=seconds,split='test' if test else 'train')


def telugu():
    human=[]
    with tarfile.open(DATA/'fleurs-te.tar.gz','r:gz') as archive:
        for member in archive:
            if member.name.endswith('.wav'):
                human.append((member.name,decode(BytesIO(archive.extractfile(member).read()))))
            if len(human)>=72:
                break
    table=pq.ParquetFile(DATA/'indic-te.parquet')
    groups=defaultdict(list)
    for batch in table.iter_batches(batch_size=32):
        for r in batch.to_pylist():
            groups[r['Target Speaker ID']].append((r['audio']['path'],decode(BytesIO(r['audio']['bytes']))))
        if sum(len(g)>=12 for g in groups.values())>=6:
            break
    targets=sorted(k for k,g in groups.items() if len(g)>=12)[:6]
    assert len(targets)==6
    for i,k in enumerate(targets):
        for y,items in enumerate([human[i*12:i*12+12],groups[k][:12]]):
            for play in (False,True):
                x=make([a for _,a in items],14,180000+i,play,True)
                yield x,dict(domain='telugu',speaker=str(k) if y else 'mix'+str(i),
                             attack='freevc24' if y else 'human',y=y,play=play,
                             ids=[uid for uid,_ in items],seconds=14,split='test')


if __name__=='__main__':
    with threadpool_limits(limits=1),ThreadPoolExecutor(4) as executor:
        rows=list(tts(False))
        features=list(executor.map(extract_features,[x for x,m in rows]))
    np.save(OUT/'tts.npy',np.stack(features))
    (OUT/'tts.json').write_text(json.dumps([m for x,m in rows]))
    print(len(rows),len(list(tts(True))),len(list(telugu())))
