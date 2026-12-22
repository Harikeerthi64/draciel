"""Freeze balanced ReplayDF partitions by device pair and original utterance."""
from pathlib import Path
import csv
import json
import random

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'datasets/ReplayDF'
OUT=ROOT/'experiments/phase16'
MODEL=ROOT/'models/phase16'
MANIFEST=Path(__file__).with_name('phase16_manifest.json')
REV='7e9b4124410455ec7837d69ded6fc8e8eda95292'
PAIRS={'test':['19041364056f','b52cbe56689a'],
       'dev':['71f98a7edddf','e6c84a12959b'],
       'train':['0220278671f0','2d2491ed5756','3859684610be','48a43214871e',
                '77163bfc865c','87f6f9a9ca86'],'extra':['7a138d4031ea','d8a68b2cda2b']}


def select():
    index={r['rfilename']:r for r in json.loads((ROOT/'tmp/replay-meta.json').read_text())['siblings']}
    rng=random.Random(1616)
    used=set()
    rows=[]
    for name,devices in PAIRS.items():
        split='test' if name=='extra' else name
        for uid in devices:
            speaker,mic=(DATA/(uid+'.txt')).read_text(encoding='utf8').strip().splitlines()
            with (DATA/(uid+'.csv')).open(encoding='utf-8-sig') as f:
                raw=list(csv.DictReader(f,delimiter='|'))
            groups={}
            for r in raw:
                path=r['recorded_file']
                assert (r['uid'],r['speaker'],r['mic'])==(uid,speaker,mic)
                assert path.startswith('wav/'+uid+'/') and path in index
                label={'bona-fide':0,'spoof':1}[r['label']]
                assert path.split('/')[2]==('spoof' if label else 'benign')
                assert path.split('/')[-2]==r['language']
                base=r['original_file'].split('/')[-1].lower()
                if base not in used:
                    groups.setdefault((r['language'],r['architecture'],label),[]).append((base,r))
            assert len(groups)==48
            for key,items in sorted(groups.items()):
                rng.shuffle(items)
                n=0
                for base,r in items:
                    if base in used:
                        continue
                    path=r['recorded_file']
                    h=index[path]['lfs']['sha256']
                    rows.append(dict(split=split,path=path,uid=uid,speaker=speaker,mic=mic,
                                     language=key[0],engine=key[1] if key[2] else 'human',
                                     y=key[2],source=base,sha256=h))
                    used.add(base)
                    n+=1
                    if n==3:
                        break
                if n!=3:
                    raise ValueError((key,n))
    print(len(rows),sum(index[r['path']]['size'] for r in rows))
    MANIFEST.write_text(json.dumps(rows,indent=1))


if __name__=='__main__':
    select()


