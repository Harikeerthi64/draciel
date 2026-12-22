"""One local analysis at a time. No user filename is used as a disk path."""
import gc
import hashlib
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

from backend.preprocessing.audio_input import FORMATS

log=logging.getLogger(__name__)


def run_case(key,metadata,data,progress,*,use_phase15=None):
    from backend.evidence.collector import analyze
    from backend.agents.workflow import investigate
    from backend.forensic.assessment import assess
    from backend.generative_ai.explanation import explain
    from backend.generative_ai import ollama
    from backend.detectors.dl import AASIST
    import torch

    if use_phase15 is None:
        use_phase15=metadata.get('phase15_revision')
    suffix='.'+metadata['format']
    if suffix not in FORMATS or hashlib.sha256(data).hexdigest()!=metadata['sha256']:
        raise ValueError('Recording integrity check failed')
    with TemporaryDirectory(prefix='voice-case-') as folder:
        source=Path(folder)/('recording'+suffix)
        source.write_bytes(data)
        try:
            try:
                evidence=analyze(data,metadata['filename'],case_id=key,progress=progress,
                                 use_phase15=use_phase15,use_phase16=metadata.get('phase16',False),
                                 automatic=metadata.get('automatic',False))
            except torch.cuda.OutOfMemoryError:
                log.warning('Retrying detection on CPU for %s',key)
                evidence=analyze(data,metadata['filename'],case_id=key,detector=AASIST('cpu'),
                                 use_phase15=use_phase15,use_phase16=metadata.get('phase16',False),
                                 automatic=metadata.get('automatic',False))
            progress('investigation',60)
            agents=investigate(evidence,source=source)
            progress('forensic_assessment',75)
            report=assess(evidence,agents,source=source)
        finally:
            if torch.cuda.is_available():
                gc.collect()
                torch.cuda.empty_cache()
    progress('explanation',88)
    explanation=explain(report)
    if explanation['generation']['mode']=='ollama':
        try:
            ollama.request('/api/generate',dict(model=ollama.MODEL,keep_alive=0,stream=False),timeout=15)
        except Exception:
            log.warning('Could not unload Ollama after case %s',key)
    if explanation['assessment_sha256']!=report['assessment_sha256']:
        raise ValueError('Explanation is not bound to assessment')
    progress('saving',98)
    return dict(evidence=evidence,agents=agents,report=report,explanation=explanation)


def work(store,stop,wake,runner):
    while not stop.is_set():
        wake.clear()
        try:
            key=store.claim()
            if not key:
                wake.wait(10)
                continue
            try:
                metadata,data=store.audio(key)
                result=runner(key,metadata,data,lambda stage,p: store.progress(key,stage,p))
                store.finish(key,result)
            except Exception:
                log.exception('Analysis failed for %s',key)
                store.fail(key)
            finally:
                data=None
        except Exception:
            log.exception('Case worker database error')
            stop.wait(2)
