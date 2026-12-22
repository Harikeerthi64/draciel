"""Reanalyze a saved recording without modifying investigation history."""
import argparse
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

from backend.pipeline import run_case
from backend.reports.pdf import render_report

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case_id')
    args = parser.parse_args()
    uri = (ROOT / 'storage/cases.sqlite3').as_uri() + '?mode=ro'
    with sqlite3.connect(uri, uri=True) as db:
        row = db.execute('SELECT metadata,audio FROM recordings WHERE case_id=?',
                         (args.case_id,)).fetchone()
    if not row:
        parser.error('Recording unavailable')
    meta = json.loads(row[0])
    key = uuid4().hex
    result = run_case(key, meta, row[1], lambda stage, pct: print(stage, pct, flush=True))
    decision = result['report']['decision']
    result['case'] = dict(case_id=key, sha256=meta['sha256'], filename=meta['filename'],
                          classification=decision['classification'], risk=decision['synthetic_speech_risk'],
                          generation=result['explanation']['generation']['mode'])
    folder = ROOT / 'output/Phase14'
    folder.mkdir(exist_ok=True)
    path = folder / (key + '.pdf')
    path.write_bytes(render_report(result))
    print(path, decision['classification'], result['evidence']['evidence'].get('E12',{}).get('score'))


if __name__ == '__main__':
    main()
