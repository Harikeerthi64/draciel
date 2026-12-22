"""Assemble audited Phase 7/8 records without voting on authenticity again."""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from backend.agents.tools import inspect_package, cross_check, recheck, require, match, number
from backend.agents.workflow import risk_assessment
from backend.preprocessing.audio_input import MAX_BYTES


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False, separators=(',', ':')).encode()).hexdigest()


def instant(value):
    dt = datetime.fromisoformat(value)
    require(dt.tzinfo is not None, 'Expected a timestamp with UTC offset')
    return dt


def check_run(package, run, analysis, validation):
    require(run['case_id']==package['case_id'], 'Case ID mismatch')
    v2 = 'E12' in package['evidence']
    require(run['policy']==('voice-risk-v2' if v2 else 'voice-risk-v1'), 'Unknown risk policy')
    match(run['analysis'],analysis,'analysis')
    match(run['validation'],validation,'validation')
    replay = run.get('replay')
    require(('replay' in run)==bool(validation.get('reasons')), 'Unexpected replay route')
    expected = [('evidence_analysis',['inspect_package'],analysis['status']),
                ('cross_validation',['cross_check'] if validation['status']=='verified' else [],
                 validation['status'])]
    if replay is not None:
        # Historical replay outcomes are reported separately from current file verification.
        status = replay['status']
        require(status in ('reproduced','changed','source_unavailable'), 'Unverified replay')
        base = recheck(package,None)
        for key in ('fusion_votes','segment_votes','refs'):
            match(replay[key],base[key],'replay.'+key)
        if status=='source_unavailable':
            match(replay,base,'replay')
        else:
            require(replay['hash_verified'] is True and (status=='changed')==bool(replay['changed']),
                    'Inconsistent replay')
            differences = replay['raw_score_differences']
            require(set(differences)=={'E04','E05','E06','E07'} and
                    all(number(x)>=0 for x in differences.values()),'Invalid replay differences')
        expected.append(('cross_validation',['recheck'],status))
    decision = risk_assessment(dict(analysis=analysis,validation=validation,replay=replay or {}))['decision']
    match(run['decision'],decision,'decision')
    expected.append(('risk_assessment',['risk_rules_v2' if v2 else 'risk_rules_v1'],decision['status']))
    require(len(run['trace'])==len(expected),'Incomplete agent trace')
    last = instant(package['timestamp'])
    for step,(agent,tools,status) in zip(run['trace'],expected):
        require((step['agent'],step['tools'],step['status'])==(agent,tools,status),'Invalid trace step')
        timestamp = instant(step['timestamp'])
        require(timestamp>=last,'Invalid investigation chronology')
        last = timestamp
    return decision


def _assess(package, runs, source):
    require(bool(runs),'Investigation required')
    e = package['evidence']
    analysis = inspect_package(package)
    quality_only = analysis['status']=='insufficient_quality'
    if quality_only:
        require(set(e)=={'E01','E02','E03'},'Unexpected model evidence after quality gate')
        match(package['assessment'],dict(classification='insufficient_quality',
              review_reasons=analysis['flags'],evidence_refs=['E02']),'quality gate')
        validation = dict(status='skipped')
    else:
        validation = cross_check(package)
    decisions = [check_run(package,r,analysis,validation) for r in runs]
    require(all(d==decisions[0] for d in decisions),'Investigation decisions disagree')
    decision = decisions[0]
    require(set(decision['evidence_refs'])<=e.keys(),'Unresolved decision reference')
    integrity = dict(expected_sha256=e['E01']['sha256'],source_check='not_supplied',
                     evidence_sha256=digest(package),investigation_sha256=[digest(r) for r in runs],
                     hash_scope='Source bytes and canonical JSON inputs')
    if source is not None:
        with Path(source).open('rb') as f:
            data = f.read(MAX_BYTES+1)
        require(len(data)<=MAX_BYTES and len(data)==e['E01']['size_bytes'] and
                hashlib.sha256(data).hexdigest()==integrity['expected_sha256'],'Audio hash or size mismatch')
        integrity['source_check']='matched'
    sections = dict(recording='E01',quality='E02',preprocessing='E03',
                    logistic_regression='E04',random_forest='E05',xgboost='E06',
                    aasist='E07',acoustic_features='E08',tree_shap='E09',
                    agreement='E10',fusion='E11',recording_fusion='E12')
    findings = {name:dict(ref=key,data=e[key]) for name,key in sections.items() if key in e}
    limitations = list(dict.fromkeys(package['limitations'] + [s for r in runs for s in r['limitations']]))
    limitations += ['A matching digest establishes byte consistency with the supplied record only.',
                    'This assessment does not establish speaker identity or intent.']
    if not quality_only:
        limitations.append('TreeSHAP describes XGBoost contributions. Segment scores cannot establish edit boundaries.')
    result = dict(schema_version=1,case_id=package['case_id'],evidence_timestamp=package['timestamp'],
                  generated_at=datetime.now(timezone.utc).isoformat(),integrity=integrity,
                  decision=decision,preliminary_assessment=package['assessment'],findings=findings,
                  evidence_index={v['ref']:'/findings/'+k+'/data' for k,v in findings.items()},
                  analysis=analysis,validation=validation,model_provenance=package.get('provenance'),
                  investigations=[dict(policy=r['policy'],trace=r['trace'],replay=r.get('replay'),
                                       input_sha256=digest(r)) for r in runs],
                  limitations=limitations)
    if not quality_only:
        stack = e['E11']['selected']
        result['interpretation'] = dict(
            agreement_reference=stack, reference_prediction=e['E11']['methods'][stack]['prediction'],
            supporting_refs=validation['supporting'], conflicting_refs=validation['conflicting'],
            segment_disagreement=validation['segment_conflict'],
            scope='Support and conflict refer to selected fusion, not the risk assessment.')
    result['assessment_sha256'] = digest(result)
    return deepcopy(result)


def assess(package, investigation, *, source=None, additional_runs=()):
    """Reject inconsistent input rather than promoting an unverified decision."""
    try:
        return _assess(package,[investigation,*additional_runs],source)
    except (KeyError,TypeError,AttributeError,IndexError,OverflowError,ZeroDivisionError) as exc:
        raise ValueError(f'Malformed forensic inputs: {exc}') from exc


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(report, path):
    content = dict(report)
    require(content.pop('assessment_sha256')==digest(content),'Assessment digest mismatch')
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
