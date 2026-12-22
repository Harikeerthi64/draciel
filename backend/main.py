"""Local single-process API. Start with python -m uvicorn backend.main:app."""
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Event, Thread
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from starlette.middleware.trustedhost import TrustedHostMiddleware
from filelock import FileLock

from backend.database.store import Store, Missing, Busy
from backend.pipeline import run_case,work
from backend.preprocessing.audio_input import MAX_BYTES, InvalidAudio, read_audio

DB=Path(__file__).resolve().parents[1]/'storage/cases.sqlite3'
ORIGINS=[f'http://{host}:{port}' for host in ('localhost','127.0.0.1') for port in (5173,8000)]


def create_app(database=DB, runner=run_case):
    store=Store(database)
    wake=Event()
    stop=Event()

    @asynccontextmanager
    async def lifespan(app):
        store.path.parent.mkdir(exist_ok=True,parents=True)
        with FileLock(str(store.path)+'.lock',timeout=0,thread_local=False):
            store.initialize()
            stop.clear()
            worker=Thread(target=work,args=(store,stop,wake,runner),name='analysis-worker',daemon=True)
            worker.start()
            app.state.worker=worker
            try:
                yield
            finally:
                stop.set()
                wake.set()
                worker.join()

    app=FastAPI(title='Voice Deepfake Investigation',version='1.0',lifespan=lifespan)
    app.add_middleware(CORSMiddleware,allow_origins=ORIGINS,allow_methods=['GET','POST','DELETE'],
                       allow_headers=['Content-Type','Range'])
    app.add_middleware(TrustedHostMiddleware,allowed_hosts=['127.0.0.1','localhost','testserver'])

    @app.middleware('http')
    async def local_requests(request: Request,call_next):
        origin=request.headers.get('origin')
        if origin and origin not in ORIGINS and origin!=str(request.base_url).rstrip('/'):
            return JSONResponse({'detail':'Local origins only'},status_code=403)
        if request.url.path.rstrip('/')=='/api/audio/upload' and request.method=='POST':
            length=request.headers.get('content-length','')
            if not length.isdigit():
                return JSONResponse({'detail':'Content-Length required'},status_code=411)
            if int(length)>MAX_BYTES+1024*1024:
                return JSONResponse({'detail':'Upload exceeds limit'},status_code=413)
        response=await call_next(request)
        response.headers['Cache-Control']='no-store'
        response.headers['X-Content-Type-Options']='nosniff'
        return response

    @app.exception_handler(Missing)
    async def missing(request,exc):
        return JSONResponse({'detail':'Unknown case'},status_code=404)

    @app.exception_handler(Busy)
    async def busy(request,exc):
        return JSONResponse({'detail':str(exc)},status_code=409)

    @app.get('/api/health')
    def health():
        with store.connect() as db:
            db.execute('SELECT count(*) FROM cases').fetchone()
        return dict(database='ok',worker=app.state.worker.is_alive())

    @app.post('/api/audio/upload',status_code=201)
    def upload(file: UploadFile, auto_analyze: bool=False, phase15: bool=False, phase16: bool=False,
               automatic: bool=False):
        """Validate a multipart audio file. Set auto_analyze=true for immediate queuing."""
        name=(file.filename or '').replace('\\','/').split('/')[-1]
        if not name or len(name)>255 or any(ord(c)<32 for c in name):
            raise HTTPException(422,'Invalid filename')
        data=file.file.read(MAX_BYTES+1)
        if len(data)>MAX_BYTES:
            raise HTTPException(413,'File over 50 MiB')
        try:
            _,metadata=read_audio(data,name)
        except InvalidAudio as exc:
            raise HTTPException(422,str(exc)) from exc
        if automatic:
            if phase15 or phase16:
                raise HTTPException(422,'Select only one analysis mode.')
            from backend.detectors import environment
            if not (environment.DIR/'windows_config.json').is_file():
                raise HTTPException(503,'Automatic mode is unavailable.')
            metadata['automatic']=True
        if phase16:
            from backend.detectors import playback
            if phase15:
                raise HTTPException(422,'Select only one analysis mode.')
            if not (playback.DIR/'fusion.json').is_file():
                raise HTTPException(503,'Phase 16 is unavailable.')
            metadata['phase16']=True
        if phase15:
            from backend.detectors import paired
            if not paired.eligible(metadata['duration_seconds']):
                raise HTTPException(422,'Phase 15 requires 12 to 40 seconds. Use standard analysis for other lengths.')
            if not (paired.directory(2)/'fusion.json').is_file():
                raise HTTPException(503,'Phase 15 is unavailable. Use standard analysis.')
            metadata['phase15_revision']=2
        case=store.create(metadata,data,auto_analyze)
        if auto_analyze:
            wake.set()
        return dict(**case,metadata=metadata)

    @app.post('/api/analyze/{case_id}',status_code=202)
    def analyze(case_id:str):
        """Queue an upload or retry a failed job. Repeated calls are idempotent."""
        case=store.enqueue(case_id)
        wake.set()
        return case

    @app.get('/api/status/{case_id}')
    def status(case_id:str):
        return store.status(case_id)

    @app.get('/api/history')
    def history(limit:Annotated[int,Query(ge=1,le=100)]=20,
                offset:Annotated[int,Query(ge=0)]=0,status:str|None=None,
                classification:str|None=None,q:Annotated[str|None,Query(max_length=255)]=None):
        return store.history(limit,offset,status,classification,q)

    @app.get('/api/audio/{case_id}')
    def audio(case_id:str):
        meta,data=store.audio(case_id)
        mime={'wav':'audio/wav','flac':'audio/flac','mp3':'audio/mpeg','ogg':'audio/ogg','m4a':'audio/mp4'}
        return Response(data,media_type=mime[meta['format']])

    @app.get('/api/results/{case_id}')
    def results(case_id:str):
        return store.results(case_id)

    @app.get('/api/evidence/{case_id}')
    def evidence(case_id:str):
        return store.results(case_id,'evidence')

    @app.get('/api/agents/{case_id}')
    def agents(case_id:str):
        return store.results(case_id,'agents')

    @app.get('/api/report/{case_id}')
    def report(case_id:str):
        return store.results(case_id,'report')

    @app.get('/api/report/{case_id}/pdf', response_class=Response,
             responses={200: {'content': {'application/pdf': {}}}})
    def download_report(case_id:str):
        from backend.reports.pdf import render_report
        record = store.results(case_id)
        try:
            content = render_report(record)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise HTTPException(409, 'Report data incomplete or inconsistent') from exc
        return Response(content, media_type='application/pdf', headers={
            'Content-Disposition': f'attachment; filename="VoxTrace-{case_id}.pdf"'
        })

    @app.get('/api/explanation/{case_id}')
    def explanation(case_id:str):
        return store.results(case_id,'explanation')

    @app.delete('/api/cases/{case_id}',status_code=204)
    def delete(case_id:str):
        store.delete(case_id)
        return Response(status_code=204)

    return app


app=create_app()
