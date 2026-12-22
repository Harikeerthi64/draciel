import io
import time
from threading import Event

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from backend.database.store import Store
from backend.main import create_app
from backend.preprocessing.audio_input import read_audio


def wav():
    f=io.BytesIO()
    sf.write(f,np.zeros(16000),16000,format='WAV')
    return f.getvalue()


def submit(client,auto=False):
    response=client.post('/api/audio/upload',params={'auto_analyze':auto},
                         files={'file':('test.wav',wav(),'audio/wav')})
    assert response.status_code==201,response.text
    return response.json()['case_id']


def wait(client,key,status='completed',timeout=15):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        r=client.get('/api/status/'+key).json()
        if r['status'] in ('completed','failed'):
            assert r['status']==status,r
            return r
        time.sleep(.05)
    pytest.fail(str(r))


def fake(key,metadata,data,progress):
    progress('saving',98)
    return dict(evidence=dict(case_id=key),agents=dict(case_id=key),
                report=dict(case_id=key,decision=dict(classification='likely_genuine',
                            synthetic_speech_risk='low')),
                explanation=dict(case_id=key,generation=dict(mode='test')))


def test_history_restart_and_deletion(tmp_path):
    db=tmp_path/'api.sqlite3'
    with TestClient(create_app(db,fake)) as c:
        assert c.get('/api/health').json()['worker']
        key=submit(c)
        assert c.get('/api/results/'+key).status_code==409
        assert c.get('/api/report/'+key+'/pdf').status_code==409
        assert c.get('/api/report/unknown/pdf').status_code==404
        assert c.get('/api/audio/'+key).content==wav()
        for _ in range(2):
            assert c.post('/api/analyze/'+key).status_code==202
        r=wait(c,key)
        assert [e['status'] for e in r['events']].count('queued')==1
        assert r['progress']==100
        assert c.get('/api/report/'+key+'/pdf').status_code==409  # incomplete fake
    with TestClient(create_app(db,fake)) as c:
        assert c.get('/api/history?q=test&status=completed&classification=likely_genuine').json()['total']==1
        assert c.get('/api/history?q=unknown').json()['total']==0
        assert c.get('/api/history?offset=1').json()['items']==[]
        assert c.get('/api/history?limit=101').status_code==422
        for item in ['evidence','agents','report','explanation']:
            assert c.get('/api/'+item+'/'+key).json()['case_id']==key
        assert c.delete('/api/cases/'+key).status_code==204
        for route in ['audio','results','status','report']:
            assert c.get('/api/'+route+'/'+key).status_code==404
        with Store(db).connect() as conn:
            for table in ('recordings','artifacts','events'):
                assert conn.execute('SELECT count(*) FROM '+table).fetchone()[0]==0


def test_errors_and_origins(tmp_path):
    with TestClient(create_app(tmp_path/'cases.db',fake)) as c:
        assert c.get('/api/history',headers={'Origin':'https://example.com'}).status_code==403
        assert c.get('/api/history',headers={'Origin':'http://localhost:5173'}).status_code==200
        assert c.post('/api/audio/upload',files={'file':('bad.wav',b'not audio')}).status_code==422
        assert c.post('/api/audio/upload',files={'file':('bad.exe',wav())}).status_code==422
        assert c.get('/api/history').json()['total']==0
        assert c.post('/api/analyze/absent').status_code==404


def test_recovery(tmp_path):
    db=tmp_path/'recover.db'
    store=Store(db)
    store.initialize()
    meta=read_audio(wav(),'test.wav')[1]
    key=store.create(meta,wav(),True)['case_id']
    assert store.claim()==key
    with TestClient(create_app(db,fake)) as c:
        assert 'recovered' in [e['stage'] for e in wait(c,key)['events']]


def test_running_and_retry(tmp_path):
    gate=Event()
    started=Event()
    def once(*args):
        if not started.is_set():
            started.set()
            gate.wait(5)
            raise ValueError('private details')
        return fake(*args)
    with TestClient(create_app(tmp_path/'test.db',once)) as c:
        key=submit(c,True)
        assert started.wait(4)
        assert c.delete('/api/cases/'+key).status_code==409
        gate.set()
        assert 'private' not in wait(c,key,'failed')['error']
        c.post('/api/analyze/'+key)
        assert wait(c,key)['error'] is None


def test_quality_gate_end_to_end(tmp_path,monkeypatch):
    from backend.generative_ai import ollama
    def offline():
        raise ConnectionError()
    monkeypatch.setattr(ollama,'identify',offline)
    with TestClient(create_app(tmp_path/'quality.db')) as c:
        key=submit(c,True)
        r=wait(c,key,timeout=90)
        assert r['classification']=='insufficient_quality'
        assert r['generation']=='template_fallback'
        out=c.get('/api/results/'+key).json()
        assert out['report']['integrity']['source_check']=='matched'
        assert out['explanation']['assessment_sha256']==out['report']['assessment_sha256']
        from pypdf import PdfReader
        from backend.reports.pdf import render_report
        response=c.get('/api/report/'+key+'/pdf')
        assert response.status_code==200
        assert response.headers['content-type']=='application/pdf'
        assert response.headers['content-disposition']==f'attachment; filename="VoxTrace-{key}.pdf"'
        assert response.headers['cache-control']=='no-store'
        pages=PdfReader(io.BytesIO(response.content)).pages
        text=' '.join(page.extract_text() for page in pages)
        for term in (key, 'Insufficient quality', 'Template fallback', 'No model estimates',
                     out['case']['sha256'],out['report']['assessment_sha256']):
            assert term in text
        for section,field in [('case','risk'),('explanation','assessment_sha256'),
                              ('evidence','case_id'),('agents','policy'),('report','generated_at')]:
            with pytest.raises(ValueError):
                render_report({**out,section:{**out[section],field:'changed'}})

def test_phase15_opt_in_and_duration_guard(tmp_path, monkeypatch):
    from backend.detectors import paired
    monkeypatch.setattr(paired,'DIR',tmp_path)
    (tmp_path/'second').mkdir()
    (tmp_path/'second/fusion.json').write_text('{}')
    db=tmp_path/'api.sqlite3'
    with TestClient(create_app(db,fake)) as client:
        route='/api/audio/upload?phase15=true'
        assert client.post(route,files={'file':('test.wav',wav())}).status_code==422
        f=io.BytesIO()
        sf.write(f,np.zeros(16000*12),16000,format='WAV')
        r=client.post(route,files={'file':('test.wav',f.getvalue())})
        assert r.status_code==201
        meta,_=Store(db).audio(r.json()['case_id'])
        assert meta['phase15_revision']==2
        default=submit(client)
        assert 'phase15_revision' not in Store(db).audio(default)[0]

def test_phase16_selection(tmp_path,monkeypatch):
    from backend.detectors import playback
    monkeypatch.setattr(playback,'DIR',tmp_path)
    db=tmp_path/'api.sqlite3'
    with TestClient(create_app(db,fake)) as client:
        files={'file':('sample.wav',wav())}
        url='/api/audio/upload?phase16=true'
        assert client.post(url,files=files).status_code==503
        (tmp_path/'fusion.json').write_text('{}')
        assert client.post(url+'&phase15=true',files=files).status_code==422
        r=client.post(url,files=files)
        assert r.status_code==201
        assert Store(db).audio(r.json()['case_id'])[0]['phase16'] is True

def test_auto_selection_persistence(tmp_path,monkeypatch):
    from backend.detectors import environment
    monkeypatch.setattr(environment,'DIR',tmp_path)
    db=tmp_path/'api.sqlite3'
    with TestClient(create_app(db,fake)) as client:
        files={'file':('a.wav',wav())}
        url='/api/audio/upload?automatic=true'
        assert client.post(url,files=files).status_code==503
        (tmp_path/'windows_config.json').write_text('{}')
        for flag in ('phase15','phase16'):
            assert client.post(url+'&'+flag+'=true',files=files).status_code==422
        r=client.post(url,files=files)
        assert r.status_code==201
        assert Store(db).audio(r.json()['case_id'])[0]['automatic'] is True
