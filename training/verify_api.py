"""Read-only localhost smoke check for completed cases. No uploads or deletion."""
from hashlib import sha256
from io import BytesIO
from pypdf import PdfReader
import json
from pathlib import Path
from urllib.request import build_opener, ProxyHandler

BASE='http://127.0.0.1:8000/api/'
client=build_opener(ProxyHandler({}))


def get(path, binary=False):
    with client.open(BASE+path,timeout=30) as response:
        data=response.read()
        return data if binary else json.loads(data)


def digest(obj):
    return sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,
                             separators=(',',':')).encode()).hexdigest()


def verify_pdf(data, full):
    pages = PdfReader(BytesIO(data), strict=True).pages
    text = ' '.join(' '.join(page.extract_text() for page in pages).split())
    row = full['case']
    for term in [row['case_id'], row['sha256'], full['report']['assessment_sha256'],
                 row['classification'].replace('_',' ').capitalize(), row['risk'].capitalize(),
                 full['explanation']['summary']]:
        assert term in text, term
    for model in full['explanation']['detector_estimates']:
        assert model['model'] in text and f"{model['estimate']:.2%}" in text
    return len(pages)


def main():
    assert get('health')==dict(database='ok',worker=True)
    items=get('history?status=completed&limit=100')['items']
    if not items:
        raise ValueError('No completed cases')
    results=[]
    for row in items:
        key=row['case_id']
        status=get('status/'+key)
        assert status['progress']==100
        assert sha256(get('audio/'+key,True)).hexdigest()==row['sha256']
        full=get('results/'+key)
        for name in ('evidence','agents','report','explanation'):
            artifact=get(name+'/'+key)
            assert artifact==full[name] and artifact['case_id']==key
        report=full['report'].copy()
        fingerprint=report.pop('assessment_sha256')
        assert fingerprint==digest(report)==full['explanation']['assessment_sha256']
        assert report['decision']==full['agents']['decision']
        assert report['integrity']['evidence_sha256']==digest(full['evidence'])
        assert report['integrity']['investigation_sha256']==[digest(full['agents'])]
        assert report['integrity']['source_check']=='matched'
        assert row['classification']==report['decision']['classification']==full['explanation']['classification']
        pages=verify_pdf(get('report/'+key+'/pdf',True),full)
        results.append(dict(case_id=key,classification=row['classification'],risk=row['risk'],pdf_pages=pages,
                            generation=row['generation'],steps=[e['stage'] for e in status['events']]))
        print(key,row['classification'],row['generation'],pages,'PDF pages')
    out=Path(__file__).resolve().parents[1]/'experiments/phase11c'
    out.mkdir(parents=True,exist_ok=True)
    (out/'verification.json').write_text(json.dumps(results,indent=2),encoding='utf8')


if __name__=='__main__':
    main()
