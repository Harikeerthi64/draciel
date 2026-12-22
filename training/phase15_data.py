"""Single-speaker samples. Pair labels by speaker and channel within every split."""
import json
from io import BytesIO
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, sosfilt, fftconvolve, resample_poly
from threadpoolctl import threadpool_limits

from backend.features import extract_features

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'experiments/phase15'
MODEL = ROOT/'models/phase15'
LA = ROOT/'datasets/ASVspoof2019_LA'


def sources():
    wild = pd.read_parquet(ROOT/'datasets/InTheWild/test-00000-of-00008.parquet')
    wild['speaker'] = wild.notes.map(lambda n: json.loads(n)['speaker'])
    names = sorted(wild.speaker.unique())
    np.random.default_rng(1313).shuffle(names)
    wild['length'] = wild.audio.map(lambda a: sf.info(BytesIO(a['bytes'])).duration)
    amounts = wild.groupby(['speaker','label']).length.sum().unstack().fillna(0).min(axis=1)
    eligible = [n for n in names[::2] if amounts[n]>=16]
    validation = set(eligible[::4])
    pools = {}
    for s in eligible + [n for n in names[1::2] if amounts[n]>=16]:
        split = 'test' if s in names[1::2] else 'dev' if s in validation else 'train'
        for y in (0,1):
            group = wild[(wild.speaker==s)&(wild.label==y)]
            pools[split,'wild',str(names.index(s)),y] = {
                'wild':[(json.loads(r.notes)['utterance_id'],r.audio['bytes']) for r in group.itertuples()]}
    for split,partition in [('train','train'),('dev','dev'),('test','eval')]:
        df = pd.read_csv(LA/(partition+'.csv'))
        if split=='test':
            df = df.drop(df.groupby('target').sample(n=40,random_state=1313).index)
            df = df.drop(df.groupby('target').sample(n=800,random_state=1314).index)
            prior = {json.loads(l)['speaker'] for l in (ROOT/'experiments/phase14/paired_speakers.jsonl').read_text().splitlines()}
            df = df[~df.speaker_id.isin(prior)]
        for s,g in df.groupby('speaker_id'):
            if g.target.nunique()!=2:
                continue
            for y,group in g.groupby('target'):
                pools[split,'la',s,y] = {a:list(zip(h.utterance_id,h.path)) for a,h in group.groupby('attack_id')}
    return pools


def playback(x, seed, test):
    rng=np.random.default_rng(seed)
    band=[rng.uniform(90,500),rng.uniform(4000,7750)]
    x=sosfilt(butter(3,band,btype='bandpass',fs=16000,output='sos'),x)
    g=rng.uniform(.8,8)
    x=np.tanh(x*g)/g
    impulse=np.zeros(10000)
    delays=rng.choice(np.arange(55,2300),size=14,replace=False)
    impulse[delays]=rng.normal(size=len(delays))
    tail = rng.normal(size=len(impulse))
    tail[:300]=0
    impulse += tail*(.08 if test else rng.uniform(.03,.15))
    impulse *= np.exp(-6.91*np.arange(len(impulse))/16000/rng.uniform(.18,.8))
    impulse *= rng.uniform(.12,.95)/np.linalg.norm(impulse)
    impulse[0]=1
    x=fftconvolve(x,impulse)[:len(x)]
    noise=rng.normal(size=len(x))
    if test or rng.random()<.5:
        noise=sosfilt(butter(2,rng.uniform(700,3600),fs=16000,output='sos'),noise)
    x+=noise/noise.std()*x.std()*10**(-rng.uniform(14,39)/20)
    if test:
        x=resample_poly(resample_poly(x,3,1),1,3)
    return x


def tasks(pools, split):
    rng=np.random.default_rng({'train':15101,'dev':15102,'test':15103}[split])
    for domain in ('la','wild'):
        speakers=sorted(s for r,d,s,y in pools if r==split and d==domain and y==0)
        rng.shuffle(speakers)
        if split=='test':
            speakers=speakers[:10 if domain=='la' else 6]
        if not speakers:
            raise ValueError('No paired speakers')
        print(split,domain,len(speakers),flush=True)
        count={'train':300,'dev':48,'test':len(speakers)}[split]
        for i in range(count):
            s=speakers[i%len(speakers)]
            seed=int(rng.integers(2**30))
            duration=int(rng.integers(12,39)) if split!='test' else 14
            for y in (0,1):
                for play in ([False,True] if split!='train' else [i%3!=0]):
                    yield split,domain,s,y,seed,duration,play,i


def sample(pools, task):
    split,d,s,y,seed,duration,play,i=task
    rng=np.random.default_rng(seed)
    choices=pools[split,d,s,y]
    attack=sorted(choices)[i%len(choices)] if split=='test' else rng.choice(sorted(choices))
    items=choices[attack]
    parts,ids=[],[]
    size=duration*16000
    length=0
    while length<size:
        for idx in rng.permutation(len(items)):
            uid,source=items[idx]
            x,rate=sf.read(BytesIO(source) if d=='wild' else LA/source,dtype='float32')
            assert rate==16000 and x.ndim==1
            pause=np.zeros(rng.integers(0,4800),dtype='float32')
            parts.extend([x,pause])
            ids.append(uid)
            length+=len(x)+len(pause)
            if length>=size:
                break
    x=np.concatenate(parts)[:size]
    x*=np.random.default_rng(seed+1).uniform(.025,.11)/max(1e-6,x.std())
    if play:
        x=playback(x,seed+2,split=='test')
    x=(x/max(1.,abs(x).max())).astype('float32')
    return x,dict(split=split,domain=d,speaker=s,y=y,seed=seed,seconds=duration,play=play,attack=str(attack),ids=ids)


def build():
    OUT.mkdir(exist_ok=True)
    pools=sources()
    def process(t):
        x,meta=sample(pools,t)
        return extract_features(x),meta
    for split in ('train','dev'):
        rows=[]
        with threadpool_limits(limits=1),ThreadPoolExecutor(4) as executor:
            for i,result in enumerate(executor.map(process,tasks(pools,split))):
                rows.append(result)
                if i%200==0:
                    print(i,flush=True)
        np.save(OUT/(split+'.npy'),np.stack([x for x,m in rows]))
        (OUT/(split+'.json')).write_text(json.dumps([m for x,m in rows]))


if __name__=='__main__':
    build()
