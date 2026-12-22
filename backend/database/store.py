"""Local SQLite case repository. The background worker owns running jobs."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from uuid import uuid4


def now():
    return datetime.now(timezone.utc).isoformat()


def encode(data):
    return json.dumps(data,allow_nan=False,separators=(',',':'))


class Missing(Exception):
    pass


class Busy(Exception):
    pass


class Store:
    def __init__(self,path):
        self.path = Path(path)

    @contextmanager
    def connect(self,write=False):
        db=sqlite3.connect(self.path,timeout=20)
        db.row_factory=sqlite3.Row
        try:
            db.execute('PRAGMA foreign_keys=ON')
            db.execute('PRAGMA secure_delete=ON')
            with db:
                db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
                yield db
        finally:
            db.close()

    def initialize(self):
        self.path.parent.mkdir(exist_ok=True,parents=True)
        with self.connect(True) as db:
            db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS cases(
                case_id TEXT PRIMARY KEY, filename TEXT NOT NULL, sha256 TEXT NOT NULL,
                duration_seconds REAL, created_at TEXT, updated_at TEXT,
                status TEXT CHECK(status IN ('uploaded','queued','running','completed','failed')),
                stage TEXT, progress INTEGER, error TEXT, classification TEXT, risk TEXT, generation TEXT
            );
            CREATE INDEX IF NOT EXISTS history ON cases(created_at DESC);
            CREATE TABLE IF NOT EXISTS recordings(
                case_id TEXT PRIMARY KEY REFERENCES cases ON DELETE CASCADE,
                metadata TEXT NOT NULL, audio BLOB NOT NULL
            );
            CREATE TABLE IF NOT EXISTS artifacts(
                case_id TEXT REFERENCES cases ON DELETE CASCADE, kind TEXT, payload TEXT NOT NULL,
                PRIMARY KEY(case_id,kind)
            );
            CREATE TABLE IF NOT EXISTS events(
                id INTEGER PRIMARY KEY, case_id TEXT REFERENCES cases ON DELETE CASCADE,
                timestamp TEXT, status TEXT, stage TEXT, progress INTEGER
            );
            CREATE INDEX IF NOT EXISTS timeline ON events(case_id,id);
            """)
            for row in db.execute("SELECT case_id FROM cases WHERE status='running'").fetchall():
                self._event(db,row[0],'queued','recovered',0)

    def _event(self,db,key,status,stage,progress,error=None):
        ts=now()
        db.execute('UPDATE cases SET updated_at=?,status=?,stage=?,progress=?,error=? WHERE case_id=?',
                   (ts,status,stage,progress,error,key))
        db.execute('INSERT INTO events(case_id,timestamp,status,stage,progress) VALUES(?,?,?,?,?)',
                   (key,ts,status,stage,progress))

    def create(self,metadata,data,start):
        key=uuid4().hex
        with self.connect(True) as db:
            db.execute('INSERT INTO cases(case_id,filename,sha256,duration_seconds,created_at) VALUES(?,?,?,?,?)',
                       (key,metadata['filename'],metadata['sha256'],metadata['duration_seconds'],now()))
            db.execute('INSERT INTO recordings VALUES(?,?,?)',(key,encode(metadata),data))
            status='queued' if start else 'uploaded'
            self._event(db,key,status,status,0)
            return self._row(db,key)

    def _row(self,db,key):
        row=db.execute('SELECT * FROM cases WHERE case_id=?',(key,)).fetchone()
        if not row:
            raise Missing()
        return dict(row)

    def status(self,key):
        with self.connect() as db:
            row=self._row(db,key)
            row['events']=[dict(r) for r in db.execute(
                'SELECT timestamp,status,stage,progress FROM events WHERE case_id=? ORDER BY id',(key,))]
            return row

    def enqueue(self,key):
        with self.connect(True) as db:
            if self._row(db,key)['status'] in ('uploaded','failed'):
                self._event(db,key,'queued','queued',0)
            return self._row(db,key)

    def claim(self):
        with self.connect(True) as db:
            row=db.execute("SELECT case_id FROM cases WHERE status='queued' ORDER BY updated_at LIMIT 1").fetchone()
            if row:
                self._event(db,row[0],'running','preprocessing',5)
                return row[0]

    def progress(self,key,stage,percent):
        with self.connect(True) as db:
            self._event(db,key,'running',stage,percent)

    def fail(self,key):
        with self.connect(True) as db:
            case=self._row(db,key)
            self._event(db,key,'failed',case['stage'],case['progress'],'Analysis failed during '+case['stage'])

    def finish(self,key,results):
        decision=results['report']['decision']
        mode=results['explanation']['generation']['mode']
        with self.connect(True) as db:
            for name,value in results.items():
                if value['case_id'] != key:
                    raise ValueError('Artifact case mismatch')
                db.execute('INSERT INTO artifacts VALUES(?,?,?)',(key,name,encode(value)))
            db.execute('UPDATE cases SET classification=?,risk=?,generation=? WHERE case_id=?',
                       (decision['classification'],decision['synthetic_speech_risk'],mode,key))
            self._event(db,key,'completed','completed',100)

    def audio(self,key):
        with self.connect() as db:
            row=db.execute('SELECT metadata,audio FROM recordings WHERE case_id=?',(key,)).fetchone()
            if not row:
                raise Missing()
            return json.loads(row[0]),row[1]

    def results(self,key,kind=None):
        with self.connect() as db:
            case=self._row(db,key)
            if case['status']!='completed':
                raise Busy('Case is '+case['status'])
            if kind:
                return json.loads(db.execute('SELECT payload FROM artifacts WHERE case_id=? AND kind=?',
                                             (key,kind)).fetchone()[0])
            return dict(case=case,**{r[0]:json.loads(r[1]) for r in db.execute(
                'SELECT kind,payload FROM artifacts WHERE case_id=?',(key,))})

    def history(self,limit,offset,status,classification,q):
        where,params=[],[]
        for col,val in [('status',status),('classification',classification)]:
            if val:
                where.append(col+'=?')
                params.append(val)
        if q:
            where.append('(instr(lower(filename),lower(?)) OR instr(case_id,?) OR sha256=?)')
            params.extend([q,q,q])
        clause=' WHERE '+' AND '.join(where) if where else ''
        with self.connect() as db:
            total=db.execute('SELECT count(*) FROM cases'+clause,params).fetchone()[0]
            items=db.execute('SELECT * FROM cases'+clause+' ORDER BY created_at DESC LIMIT ? OFFSET ?',
                             [*params,limit,offset])
            return dict(total=total,items=[dict(r) for r in items],limit=limit,offset=offset)

    def delete(self,key):
        with self.connect(True) as db:
            if self._row(db,key)['status']=='running':
                raise Busy('Cannot delete a running case')
            db.execute('DELETE FROM cases WHERE case_id=?',(key,))
