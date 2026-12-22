"""Score explicitly specified saved cases, preserving history. No labels enter inference."""
import argparse
import json
import sqlite3
from uuid import uuid4
import numpy as np
import torch
from backend.pipeline import run_case
from backend.reports.pdf import render_report
from backend.detectors.recording import reconstruct
from backend.features import FEATURE_NAMES
from training.phase15_data import ROOT


def run(case_ids,revision=1,phase16=False):
    torch.set_num_threads(3)
    folder=ROOT/('output/Phase16' if phase16 else 'output/Phase15')
    field='phase16' if phase16 else 'phase15'
    folder.mkdir(exist_ok=True)
    uri=(ROOT/'storage/cases.sqlite3').as_uri()+'?mode=ro'
    with sqlite3.connect(uri,uri=True) as db:
        for case_id in case_ids:
            row=db.execute('select metadata,audio from recordings where case_id=?',(case_id,)).fetchone()
            if not row:
                raise ValueError('Unknown case')
            meta=json.loads(row[0])
            meta['phase16']=phase16
            key=uuid4().hex
            r=run_case(key,meta,row[1],lambda *_:None,use_phase15=False if phase16 else revision)
            e=r['evidence']['evidence']
            current=e.get('E12',{})
            if field not in current:
                print('Outside requested scope',case_id,flush=True)
                continue
            X=np.array([[e['E08'][k] for k in FEATURE_NAMES]],dtype=np.float32)
            prior=reconstruct(e,X,current['windows'],use_room=True)
            d=r['report']['decision']
            r['case']=dict(case_id=key,sha256=meta['sha256'],filename=meta['filename'],
                           classification=d['classification'],risk=d['synthetic_speech_risk'],
                           generation=r['explanation']['generation']['mode'])
            pdf=render_report(r)
            stem=folder/key
            stem.with_suffix('.pdf').write_bytes(pdf)
            result=dict(phase=field,revision=revision,duration=meta['duration_seconds'],baseline=prior['score'],candidate=current['score'],
                        decision=d['classification'],review=d['status'],replay=r['agents']['replay']['status'],
                        inputs=current[field]['inputs'],report=key+'.pdf')
            stem.with_suffix('.json').write_text(json.dumps(result,indent=2))
            print(result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case_ids',nargs='+')
    parser.add_argument('--revision',type=int,choices=[1,2],default=1)
    parser.add_argument('--phase16',action='store_true')
    args=parser.parse_args()
    run(args.case_ids,args.revision,args.phase16)
