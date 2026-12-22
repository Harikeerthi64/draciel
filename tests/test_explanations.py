import json
from pathlib import Path
import pytest
from backend.generative_ai import explanation as g


def case(name):
    path=Path('experiments/phase9')/(name+'.json')
    if not path.exists():
        pytest.skip('Run Phase 9 first')
    return json.loads(path.read_text(encoding='utf8'))


@pytest.mark.parametrize('name',['genuine','synthetic','conflict','saved_upload','controlled'])
def test_fallback(name,monkeypatch):
    r=case(name)
    def offline():
        raise ConnectionError()
    monkeypatch.setattr(g.ollama,'identify',offline)
    result=g.explain(r)
    assert result['generation']['mode']=='template_fallback'
    assert result['classification']==r['decision']['classification']
    assert result['synthetic_speech_risk']==r['decision']['synthetic_speech_risk']
    assert all(set(item['refs'])<=r['evidence_index'].keys() for item in result['evidence'])
    with pytest.raises(ConnectionError):
        g.explain(r,require_ollama=True)


def test_assessment_integrity():
    report=case('conflict')
    report['decision']['classification']='likely_synthetic'
    with pytest.raises(ValueError,match='digest'):
        g.explain(report)
    report.pop('assessment_sha256')
    report['assessment_sha256']=g.digest(report)
    with pytest.raises(ValueError,match='Conflict'):
        g.explain(report)


@pytest.mark.parametrize('claim',['The audio is definitely genuine.', 'The audio is synthetic.',
    'The audio is likely genuine with 99 percent certainty.', 'The pitch suggests likely genuine speech.',
    'The result is likely genuine [E99].'])
def test_bad_generation(claim):
    facts,_=g.facts_from(case('genuine'))
    with pytest.raises(ValueError):
        g.schema_text(dict(summary=claim,technical='The detectors agree.'),facts)


def test_judge_retry(monkeypatch):
    calls=[]
    def generate(system,prompt,*args,**kwargs):
        calls.append(prompt)
        if system==g.JUDGE:
            return dict(supported=False)
        return dict(summary='The assessment is likely genuine. The four models support genuine speech.',
                    technical='The selected fusion method favored genuine speech, matching the individual predictions.')
    monkeypatch.setattr(g.ollama,'generate',generate)
    monkeypatch.setattr(g.ollama,'identify',lambda: {})
    report=case('genuine')
    result=g.explain(report)
    assert len(calls)==4 and result['generation']['mode']=='template_fallback'
    assert all(report['case_id'] not in c and '.flac' not in c for c in calls)


def test_quality_gate():
    from backend.forensic.assessment import assess
    from backend.evidence.collector import analyze
    from backend.agents.workflow import investigate
    import io
    import numpy as np
    import soundfile as sf
    buf=io.BytesIO()
    sf.write(buf,np.zeros(16000),16000,format='WAV')
    package=analyze(buf.getvalue(),'silent.wav')
    report=assess(package,investigate(package))
    facts,records=g.facts_from(report)
    assert facts['quality_gate']
    assert len(g.evidence_notes(report,records,facts))==2

def test_published_examples():
    folder=Path('experiments/phase10')
    if not (folder/'index.html').exists():
        pytest.skip('Run training.explain_examples first')
    for name in ('genuine','synthetic','conflict','controlled','saved_upload'):
        report=case(name)
        r=json.loads((folder/(name+'.json')).read_text(encoding='utf8'))
        facts,records=g.facts_from(report)
        assert r['assessment_sha256']==report['assessment_sha256']
        assert r['classification']==report['decision']['classification']
        assert r['synthetic_speech_risk']==facts['risk']
        assert r['generation']['mode']=='ollama' and r['generation']['semantic_check']=='passed'
        assert r['evidence']==g.evidence_notes(report,records,facts)
        assert set(r['prose_refs'])<=records.keys()
        assert r['segments']==records['E07']['segments']
        for m in r['detector_estimates']:
            assert m['estimate']==records[m['ref']]['synthetic_probability']
        for k,pattern in g.language(facts).items():
            assert g.re.fullmatch(pattern,r[k])

