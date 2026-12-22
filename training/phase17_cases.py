"""Run automatic cases through the full pipeline without modifying history."""
import json,sqlite3
from pathlib import Path
from uuid import uuid4
import torch
from backend.pipeline import run_case
from backend.reports.pdf import render_report
from backend.preprocessing.audio_input import read_audio
from training.phase17_fit import ROOT


def samples():
    cases=['c40da94f38ad47d690713c95445d96f3','7220f96061af4fcbab86a6b832fa7431',
           '426d2864f2a643a3aa5f710167d088a4','e2846f1d8c2f45cfa9914d4554ec21ad',
           '5dc1e1dc9b0a4fa0ad392156f2cb67e1']
    with sqlite3.connect((ROOT/'storage/cases.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
        for i,k in enumerate(cases):
            data=db.execute('select audio from recordings where case_id=?',(k,)).fetchone()[0]
            yield ['translator1','translator2','translator3','direct_ai','song'][i],data,'sample.wav' if i<4 else 'sample.mp3'
    for i,t in enumerate(['3.59.11','6.31.39']):
        file=Path.home()/'Downloads'/('WhatsApp Audio 2026-12-17 at '+t+' PM.mp3')
        yield 'whatsapp'+str(i+1),file.read_bytes(),'sample.mp3'


if __name__=='__main__':
    torch.set_num_threads(3)
    folder=ROOT/'output/Phase17/windows'
    folder.mkdir(exist_ok=True)
    for name,data,filename in samples():
        _,meta=read_audio(data,filename)
        meta['automatic']=True
        key=uuid4().hex
        r=run_case(key,meta,data,lambda *_:None)
        d=r['report']['decision']
        c=r['evidence']['evidence'].get('E12',{})
        env=c.get('environment',{})
        r['case']=dict(case_id=key,sha256=meta['sha256'],filename=filename,classification=d['classification'],
                       risk=d['synthetic_speech_risk'],generation=r['explanation']['generation']['mode'])
        pdf=render_report(r)
        (folder/(name+'.pdf')).write_bytes(pdf)
        result=dict(seconds=meta['duration_seconds'],environment=env,decision=d['classification'],
                    score=c.get('score'),replay=r['agents'].get('replay',{}).get('status'))
        (folder/(name+'.json')).write_text(json.dumps(result,indent=2))
        print(name,env.get('method'),result['decision'],result['replay'],flush=True)
