"""Download only the pinned, checksummed academic evaluation assets."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import os
from urllib.request import urlopen
from urllib.parse import quote
from tempfile import NamedTemporaryFile

DATA=Path(__file__).resolve().parents[1]/'datasets/phase15'
FILES=[
    ('google/fleurs','70bb2e84b976b7e960aa89f1c648e09c59f894dd','data/te_in/audio/test.tar.gz',
     'fleurs-test.tar.gz','65d764ab4c3e9531eb61ffea4d0a78832d520f238ef0f339a7871f19c1653fd8'),
    ('vdivyasharma/IndicSynth','c0a10386b723717aff682f757bd67f72983f269f','Telugu/train-00014-of-00129.parquet',
     'indic-test.parquet','5dcb964b432c9ee259b5946fbc1b88f2eaaa2eace6e055bc5edc6b99d2ed58f5'),
    ('google/fleurs','70bb2e84b976b7e960aa89f1c648e09c59f894dd','data/te_in/audio/dev.tar.gz',
     'fleurs-te.tar.gz','2ac52fa35be22b05ad041e2a2a443d10f4ef59449db07fe42cd644eb81ed7123'),
    ('vdivyasharma/IndicSynth','c0a10386b723717aff682f757bd67f72983f269f','Telugu/train-00002-of-00129.parquet',
     'indic-te.parquet','d1e3da6d02183b3e056d77a79854401fbe3ac63c03b8a3d112634d7ba2ba7ca3')
]


def verify(path,expected):
    with path.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=expected:
            raise ValueError('Unexpected checksum for '+path.name)


def download(item):
    project,revision,source,name,digest=item
    target=DATA/name
    if target.exists():
        verify(target,digest)
        return
    url=f'https://huggingface.co/datasets/{project}/resolve/{revision}/{quote(source)}'
    with NamedTemporaryFile(dir=target.parent,delete=False) as tmp:
        with urlopen(url,timeout=120) as response:
            for chunk in iter(lambda:response.read(1024*1024),b''):
                tmp.write(chunk)
    verify(Path(tmp.name),digest)
    os.replace(tmp.name,target)


def main():
    folder=DATA/'mlaad'
    folder.mkdir(exist_ok=True,parents=True)
    items=json.loads(Path(__file__).with_name('phase15_mlaad.json').read_text())
    files=FILES.copy()
    extra=json.loads(Path(__file__).with_name('phase15_extra.json').read_text())
    for row in items+extra:
        path=row['rfilename']
        engine=path.split('/')[2]
        digest=row['lfs']['sha256']
        files.append(('mueller91/MLAAD-tiny','9143e5ea709575ebab6bec52840a1043aada7bb1',
                      path,f'mlaad/{engine}-{digest}.wav',digest))
    with ThreadPoolExecutor(4) as executor:
        list(executor.map(download,files))
    (folder/'manifest.json').write_text(json.dumps(items,indent=2))
    (folder/'extra.json').write_text(json.dumps(extra,indent=2))
    print('Verified',len(files),'files')


if __name__=='__main__':
    main()
