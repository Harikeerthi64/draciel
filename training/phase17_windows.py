"""Match the crop and normalization of direct and physical playback data."""
from types import SimpleNamespace
from training.phase17_fit import OUT,ROOT,MODEL,np,json,XGBClassifier,ThreadPoolExecutor,threadpool_limits,sha,SCHEMA
from training.phase15_data import sources,tasks,sample
from backend.detectors.playback import crops
from backend.preprocessing.pipeline import speech_regions


def physical(split):
    p=ROOT/'experiments/phase16'
    return np.load(p/(split+'.npy')), [len(r['spans']) for r in json.loads((p/(split+'.json')).read_text()) if r['spans']]


def scores(m,x,lens):
    return np.array([s.mean() for s in np.split(m.predict_proba(x)[:,1].astype(float),np.cumsum(lens)[:-1])])


def build():
    pools=sources()
    def extract(t):
        x,_=sample(pools,t)
        audio=SimpleNamespace(samples=x,report={'speech_regions':speech_regions(x)})
        return crops(audio)[1],int(t[-2])
    for split in ('train','dev','test'):
        items=[t for t in tasks(pools,split) if not t[-2] or (split=='train' and t[-1]%4==0)]
        with threadpool_limits(limits=1),ThreadPoolExecutor(4) as pool:
            rows=[(x,y) for x,y in pool.map(extract,items) if len(x)]
        np.savez(OUT/(split+'_crops.npz'),x=np.vstack([x for x,y in rows]),
                 y=[y for x,y in rows],n=[len(x) for x,y in rows])
        print(split,len(rows),flush=True)


def fit():
    a=np.load(OUT/'train_crops.npz')
    pos,n=physical('train')
    X=np.vstack([a['x'],pos])
    y=np.r_[np.repeat(a['y'],a['n']),np.ones(len(pos))]
    weights=np.where(y==1,len(y)/(2*y.sum()),len(y)/(2*(1-y).sum()))
    m=XGBClassifier(n_jobs=4,max_depth=4,n_estimators=150,learning_rate=.07,
                    colsample_bytree=.7,subsample=.85,random_state=1717)
    m.fit(X,y,sample_weight=weights)
    m.save_model(MODEL/'windows.json')
    a=np.load(OUT/'dev_crops.npz')
    neg=scores(m,a['x'],a['n'])
    pos=scores(m,*physical('dev'))
    cutoff=float(max(np.arange(10,91)/100,key=lambda t:(np.mean(pos>=t)+np.mean(neg<t),-abs(t-.5))))
    cfg=dict(version=17,schema=SCHEMA,sha256=sha(MODEL/'windows.json'),cutoff=cutoff,
             dev_direct=int(sum(neg<cutoff)),dev_physical=int(sum(pos>=cutoff)))
    (MODEL/'windows_config.json').write_text(json.dumps(cfg,indent=2))
    print(cfg)


if __name__=='__main__':
    build()
    fit()
