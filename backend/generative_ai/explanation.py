"""Evidence-bound local generation. All model decisions come from Phase 9."""
from datetime import datetime, timezone
import hashlib
import http.client
import json
import re

from . import ollama

NAMES = {'E04':'Logistic regression','E05':'Random forest','E06':'XGBoost','E07':'AASIST'}
OUTPUT = {'type':'object','properties':{k:{'type':'string'} for k in ('summary','technical')},
          'required':['summary','technical'],'additionalProperties':False}
CHECK = {'type':'object','properties':{'supported':{'type':'boolean'}},
         'required':['supported'],'additionalProperties':False}
SYSTEM = """Write concise English explanations of a fixed forensic assessment. Never classify audio yourself.
Use only the supplied facts. Write two fields. For summary, give a plain-language sentence explaining the result
using the exact assessment phrase, then explain the agreement or disagreement. For technical, explain the
detector findings and how the selected fusion relates to them. Mention differing windows when present.
Use no digits, percentages, citations, risk grades, invented acoustic properties, causes, identity claims or
outside context. Do not assert certainty. Use 'the detectors' for agreement. Where they disagree, say so
without naming individual models. Do not call a vote independent. Keep each field under fifty words."""
JUDGE = """Check both texts against the supplied findings. Return supported=true only if all factual claims
are entailed. Reject invented causes, changed verdicts, reversed model predictions, incorrect agreement,
unsupported acoustic claims or assertions of certainty. A fusion vote cannot resolve an inconclusive case."""


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(obj):
    data = json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    return hashlib.sha256(data.encode()).hexdigest()


def facts_from(report):
    body = dict(report)
    require(body.pop('assessment_sha256',None)==digest(body),'Invalid assessment digest')
    require(report['schema_version']==1,'Unsupported assessment schema')
    d = report['decision']
    records = {v['ref']:v['data'] for v in report['findings'].values()}
    index = {v['ref']:f'/findings/{k}/data' for k,v in report['findings'].items()}
    require(index==report['evidence_index'] and len(records)==len(report['findings'])
            and set(d['evidence_refs'])==set(records),'Invalid evidence references')
    quality = d['classification']=='insufficient_quality'
    if quality:
        require(set(records)=={'E01','E02','E03'} and records['E02']['status']=='review'
                and d['synthetic_speech_risk']=='undetermined' and d['status']=='review',
                'Invalid quality assessment')
        return dict(assessment='insufficient quality',risk='undetermined',quality_gate=True),records
    v2 = 'E12' in records
    require(set(records)=={f'E{i:02}' for i in range(1,13 if v2 else 12)} and report['validation']['status']=='verified'
            and records['E02']['status']=='ok','Unverified findings')
    groups = {'genuine':[], 'synthetic':[]}
    for ref,name in NAMES.items():
        m = records[ref]
        expected = 'synthetic' if m['raw_score']>=m['raw_threshold'] else 'genuine'
        require(m['prediction']==expected and 0<=m['synthetic_probability']<=1,'Invalid detector')
        groups[expected].append(name)
    fusion = records['E11']
    method = fusion['methods'][fusion['selected']]
    selected = method['prediction']
    require(selected==('synthetic' if method['score']>=method['threshold'] else 'genuine')
            and selected==report['interpretation']['reference_prediction'],'Invalid fusion')
    n = len(groups['synthetic'])
    require(n==records['E10']['synthetic_votes']==report['validation']['synthetic_votes'],
            'Inconsistent vote count')
    windows = [s['prediction'] for s in records['E07']['segments']]
    require(windows and set(windows)<={'genuine','synthetic'} and windows[0]==records['E07']['prediction']
            and (len(set(windows))>1)==report['validation']['segment_conflict'],'Invalid windows')
    mixed = len(set(windows))>1
    conflict = len(groups[selected])!=4
    if v2:
        from backend.detectors.recording import combine, vector, decision_checks
        current=records['E12']
        if 'environment' in current:
            from backend.detectors.environment import choose
            env=current['environment']
            expected=choose(records['E01']['duration_seconds'],env['high_fraction'],env['edge_fraction'],
                            env['playback_score'],env['cutoff'])
            selected_mode='call' if 'call' in current else 'playback' if 'phase16' in current else 'standard'
            require(expected==(env['method'],env['reason']) and env['method']==selected_mode
                    and 'automatic_environment_review' in current['review_reasons'],'Invalid environment selection')
        inputs=vector(current['inputs']['adapted_xgboost'],
                      [s['raw_score'] for s in records['E07']['segments']],current['windows'])
        outcome=combine(inputs,current['config'])
        if 'phase16' in current:
            from backend.detectors import playback
            item=current['phase16']
            require(not {'call','room','phase15'}.intersection(current)
                    and 'physical_playback_review' in current['review_reasons']
                    and abs(item['reference_score']-outcome['score'])<1e-7,
                    'Invalid Phase 16 evidence')
            spans=[(w['start'],w['end'],w['speech']) for w in current['windows']]
            outcome=playback.combine(item['windows'],spans,item['config'])
            require(item['inputs']==outcome['phase16']['inputs'],'Invalid Phase 16 inputs')
        if 'phase15' in current:
            from backend.detectors import paired
            item=current['phase15']
            require(not {'call','room'}.intersection(current)
                    and paired.eligible(records['E01']['duration_seconds'])
                    and 'experimental_paired_fusion' in current['review_reasons']
                    and abs(item['reference_score']-outcome['score'])<1e-7
                    and abs(item['inputs']['aasist_mean']-inputs[1])<1e-7,
                    'Invalid Phase 15 evidence')
            score=paired.calculate([item['inputs'][k] for k in paired.FIELDS],item['config'])
            outcome=dict(score=score,prediction='synthetic' if score>=.5 else 'genuine')
        if 'room' in current:
            from backend.detectors.room import fuse
            outcome=fuse(outcome['score'],inputs[0],selected,current['room']['margin'])
            require('call' not in current and outcome['room']==current['room']
                    and 'experimental_room_fusion' in current['review_reasons'],
                    'Invalid room evidence')
        if 'call' in current:
            from backend.detectors.recording import call_result
            from backend.detectors.telephone import eligible
            call=current['call']
            require(eligible(records['E01']['duration_seconds'],call['high_fraction'],call['edge_fraction'])
                    and 'limited_bandwidth_call' in current['review_reasons']
                    and outcome['prediction']==current['wideband']['prediction']
                    and abs(outcome['score']-current['wideband']['score'])<1e-7,'Invalid call evidence')
            outcome=call_result(call['margin'])
        require(abs(outcome['score']-current['score'])<1e-7 and
                outcome['prediction']==current['prediction']==report['validation']['recording_prediction'],
                'Recording fusion mismatch')
        review=bool(decision_checks(records))
        replayed=all((item.get('replay') or {}).get('status')=='reproduced'
                     for item in report['investigations'])
        withheld=review and not replayed
        risk=('undetermined' if withheld else 'medium' if review else
              'high' if current['prediction']=='synthetic' else 'low')
        require(d['classification']==('inconclusive' if withheld else 'likely_'+current['prediction'])
                and d['status']==('review' if review else 'assessed')
                and d['synthetic_speech_risk']==risk,'Recording assessment mismatch')
    elif conflict or mixed:
        require(d['classification']=='inconclusive' and d['status']=='review'
                and d['synthetic_speech_risk'] in ('medium','undetermined'),'Conflict overridden')
    else:
        require(d['classification']=='likely_'+selected and d['status']=='assessed'
                and d['synthetic_speech_risk']==('low' if n==0 else 'high'),'Decision mismatch')
    facts = dict(assessment=d['classification'].replace('_',' '),risk=d['synthetic_speech_risk'],
                 detectors=groups,selected_fusion=selected,model_conflict=conflict,
                 windows_disagree=mixed,review_required=d['status']=='review')
    if v2:
        facts['recording_prediction']=current['prediction']
        facts['call_model']='call' in current
    return facts,records


def schema_text(text, facts):
    require(isinstance(text,dict) and set(text)=={'summary','technical'},'Unexpected fields')
    for item in text.values():
        require(isinstance(item,str) and 12<=len(item)<=460 and
                re.fullmatch(r"[A-Za-z ,.'()-]+",item),'Unexpected characters or numbers')
    full = ' '.join(text.values()).lower()
    require(facts['assessment'] in text['summary'].lower(),'Missing decision')
    require(not re.search(r'\b(proves?|definitely|confirms?|confirmed|certain|guaranteed|clearly|undoubtedly|'
                          r'patterns?|artificial|clear|distortion|manipulation|fakes?|pitch|frequency|noise|fraud|impersonation|artifacts?|cloned|edited|'
                          r'low|medium|high|percent|confidence|risk|independent|identity)\b',full),
            'Unsupported claim or risk wording')
    if facts.get('quality_gate'):
        require(not re.search(r'genuine|synthetic|fake',full),'Quality gate bypassed')
        return
    if 'recording_prediction' in facts:
        require(all(re.fullmatch(pattern,text[k]) for k,pattern in language(facts).items()),
                'Invalid full-recording explanation')
        return
    if facts['model_conflict']:
        require(re.search(r'disagree|conflict|split|differ|mixed|divided|inconsistent',full)
                and not re.search(r'unanimous|all (?:four )?detectors agree|likely (?:genuine|synthetic)',full),
                'Unresolved conflict omitted')
    elif facts['assessment']!='inconclusive':
        other = 'genuine' if facts['selected_fusion']=='synthetic' else 'synthetic'
        require(other not in full and not re.search(r'disagree|conflict|inconclusive|split',full),
                'Contradictory explanation')
    if facts['windows_disagree']:
        require(re.search(r'window|segment|portion|section|part of|parts of',full),'Segment conflict omitted')
    else:
        require(not re.search(r'differing windows|segments disagree|mixed segments',full),
                'Invented window conflict')


def language(facts):
    """Case-specific grammar limits generation to supported propositions."""
    if facts.get('quality_gate'):
        return dict(summary=r'The recording has insufficient quality[.] (Please provide a clearer sample|A clearer recording is needed)[.]',
                    technical=r'The (quality checks|quality gate) stopped analysis before (detection|classification)[.]')
    label = facts['assessment']
    direction = facts['selected_fusion']
    if 'recording_prediction' in facts:
        summary = 'The assessment is '+label+'[.]'
        if facts['review_required']:
            summary += ' (Further review is needed|This case needs review)[.]'
        method = 'The narrowband call model' if facts['call_model'] else 'Full recording fusion'
        detail = method+' (favored|predicted) '+facts['recording_prediction']+' speech[.]'
        if facts['model_conflict']:
            detail += ' The original detectors disagree with one another or with the reference stack[.]'
        if facts['windows_disagree']:
            detail += ' Different windows yielded different predictions[.]'
        return dict(summary=summary,technical=detail)
    if facts['model_conflict']:
        why = '(The detectors disagree|The models gave conflicting results|The detectors returned different predictions)'
    else:
        why = '(All four detectors|The four models) (favor|support) '+direction+' speech'
    if facts['windows_disagree']:
        why += ' (and|while) (different windows|different segments) (yielded|received) different predictions'
    summary = 'The assessment is '+label+'[.] '+why+'[.]'
    if label=='inconclusive':
        summary += ' (This case needs review|Further review is needed)[.]'
    intro = '(The selected fusion method|The fusion model) (favored|predicted) '+direction+' speech'
    if label=='inconclusive':
        technical = intro+', but (the disagreement remains unresolved|the evidence remains inconsistent)[.]'
    else:
        technical = intro+', (matching|in line with) (all four detector outputs|the individual predictions)[.]'
    return dict(summary=summary,technical=technical)


def review_context(facts):
    source = 'Final assessment: '+facts['assessment']+'. '
    if facts.get('quality_gate'):
        return source+'Quality checks stopped detection. A clearer recording is needed.'
    if 'recording_prediction' in facts:
        return source+('The narrowband call model' if facts['call_model'] else 'Recording fusion')+' favored '+facts['recording_prediction']+'. '+json.dumps(facts)
    source += 'The selected fusion method favored '+facts['selected_fusion']+' speech. '
    source += ('The detectors disagree. ' if facts['model_conflict'] else
               'All four detectors agree with the fusion model. ')
    if facts['windows_disagree']:
        source += 'Different windows received different predictions. '
    if facts['review_required']:
        source += 'This disagreement remains unresolved and requires further review.'
    return source


def write_prose(facts):
    model = ollama.identify()
    patterns = language(facts)
    schema = json.loads(json.dumps(OUTPUT))
    for key,pattern in patterns.items():
        schema['properties'][key]['pattern']='^'+pattern+'$'
    prompt = json.dumps(facts)
    for attempt in range(2):
        try:
            text = ollama.generate(SYSTEM,prompt,schema,seed=42+attempt)
            schema_text(text,facts)
            for key,pattern in patterns.items():
                require(re.fullmatch(pattern,text[key]),'Outside supported language')
            verdict = ollama.generate(JUDGE,json.dumps(dict(facts=review_context(facts),text=text)),CHECK)
            require(verdict.get('supported') is True,'Semantic check rejected explanation')
            return text,dict(mode='ollama',model=model,attempts=attempt+1,semantic_check='passed',
                             constraints='Case-specific grammar and locked verdict')
        except (ValueError,TypeError,AttributeError):
            if attempt:
                raise
            prompt += '\nPrefer simple phrasing. Only describe the supplied findings.'


def fallback(facts):
    if 'recording_prediction' in facts:
        return {key:pattern.replace('[.]','.').replace('(favored|predicted)','favored')
                .replace('(Further review is needed|This case needs review)','Further review is needed')
                for key,pattern in language(facts).items()}
    if facts.get('quality_gate'):
        return dict(summary='The recording has insufficient quality for assessment.',
                    technical='The audio quality checks stopped the analysis before detection.')
    reason = ('The detectors disagree.' if facts['model_conflict'] else
              'The detectors agree with the selected fusion result.')
    if facts['windows_disagree']:
        reason += ' The recording windows also yielded different predictions.'
    return dict(summary='The assessment is '+facts['assessment']+'. '+reason,
                technical='The selected fusion result was '+facts['selected_fusion']+'. '+reason)


def evidence_notes(report, records, facts):
    notes = []
    def add(text, *refs):
        notes.append(dict(text=text,refs=list(refs)))
    q = records['E02']
    add(f"Speech was detected in {q['speech_coverage']:.1%} of the recording.",'E02','E03')
    if facts.get('quality_gate'):
        add('The quality gate stopped inference. Use a clearer recording with more speech.','E02')
        return notes
    for label in ('genuine','synthetic'):
        refs = [k for k in NAMES if records[k]['prediction']==label]
        if refs:
            names = [NAMES[k] for k in refs]
            subject = ' and '.join(names) if len(names)<3 else ', '.join(names[:-1])+', and '+names[-1]
            add(subject+' classified the recording as '+label+'.',*refs)
    if 'E12' in records:
        current=records['E12']
        if 'environment' in current:
            env=current['environment']
            add(f"Automatic selection used {env['method']} analysis. The recording channel is estimated. "
                "The channel does not establish whether speech is synthetic.",'E12')
        if 'call' in current:
            add(f"The limited-bandwidth model favored {current['prediction']} speech. "
                f"General fusion favored {current['wideband']['prediction']} speech. "
                "The call model uses simulated training channels. Review is required.",'E12')
        elif 'phase16' in current:
            add(f"Phase 16 favored {current['prediction']} speech. Two classifiers trained on physical "
                "speaker playback supplied the recording score. Review is required. "
                "This result does not establish which device or voice generator was used.",'E12')
        elif 'phase15' in current:
            add(f"Phase 15 fusion favored {current['prediction']} speech. It uses two acoustic models "
                "and the mean AASIST score across the recording. Playback training used simulated rooms. "
                "Review is required.",'E07','E08','E12')
        elif 'room' in current:
            branch=current['room']['branch']
            detail={'original':'The original score was retained.',
                    'room_blend':'The original score was averaged with the playback-trained detector score.',
                    'acoustic_blend':'The reference stack agreed with the adapted acoustic detector. '
                                     'Its acoustic score was averaged with the borderline original score.'}[branch]
            add(f"Recording fusion favored {current['prediction']} speech. {detail} "
                "Playback training used simulated rooms. Review is required.",'E11','E12')
        else:
            add(f"Recording fusion favored {current['prediction']} speech using the adapted acoustic model, "
                f"{len(records['E07']['segments'])} AASIST windows and {len(current['windows'])} Dhwani windows. "
                "The score is experimental.",'E07','E12')
    add(('The reference stack favored ' if 'E12' in records else 'The selected fusion method favored ')+facts['selected_fusion']+
        ' speech. It combines the same detector outputs and adds no independent vote.','E10','E11')
    if facts['windows_disagree']:
        change = next(s for s in records['E07']['segments'] if s['prediction']!=records['E07']['prediction'])
        add(f"AASIST first differed from its initial prediction in the window from "
            f"{change['start_seconds']:.4f} to {change['end_seconds']:.4f} seconds. "
            "This window cannot establish an edit boundary.",'E07')
    if any(r.get('replay') and r['replay']['status']=='reproduced' for r in report['investigations']):
        if 'E12' in records:
            add('Reanalysis reproduced the scores and decisions. Review is still recommended.','E01','E12')
        else:
            add('Reanalysis reproduced the detector decisions and left the conflict unresolved.','E01','E04','E05','E06','E07')
    top = records['E09']['top'][0]
    require(re.fullmatch('[a-z0-9_]+',top['feature']) and
            records['E08'][top['feature']]==top['value'],'Invalid SHAP feature')
    direction = 'synthetic' if top['contribution']>0 else 'genuine'
    if top['contribution']:
        add(f"The largest recorded TreeSHAP contribution, {top['feature']} ({top['contribution']:+.3f}), "
            f"pushed the XGBoost raw score toward {direction}. This describes model behavior only.",'E06','E08','E09')
    return notes


def explain(report, *, require_ollama=False):
    facts,records = facts_from(report)
    notes = evidence_notes(report,records,facts)
    try:
        text,meta = write_prose(facts)
    except (OSError,ValueError,KeyError,AttributeError,TypeError,http.client.HTTPException) as exc:
        if require_ollama:
            raise
        text,meta = fallback(facts),dict(mode='template_fallback',reason=type(exc).__name__)
    refs = ['E02','E03'] if facts.get('quality_gate') else [*NAMES,'E10','E11']
    if 'E12' in records:
        refs.append('E12')
    return dict(schema_version=1,case_id=report['case_id'],assessment_sha256=report['assessment_sha256'],
                generated_at=datetime.now(timezone.utc).isoformat(),generation=meta,
                classification=report['decision']['classification'],synthetic_speech_risk=facts['risk'],
                review_required=report['decision']['status']=='review',
                summary=text['summary'],technical=text['technical'],prose_refs=refs,
                risk_explanation=('The recording policy assigned '+facts['risk']+' risk. '+
                    ('Review the flagged evidence before relying on this estimate.' if facts['review_required']
                     else 'No recording review rule triggered.') if 'E12' in records else
                    'The risk is undetermined because the audio failed quality checks.'
                    if facts.get('quality_gate') else
                    'The investigation assigned '+facts['risk']+' synthetic-speech risk. '+
                    ('Conflicting evidence requires review.' if facts['review_required']
                     else 'The detectors and selected fusion agreed.')),
                detector_estimates=[dict(ref=k,model=name,estimate=records[k]['synthetic_probability'],
                                         prediction=records[k]['prediction']) for k,name in NAMES.items() if k in records],
                evidence=notes,segments=records.get('E07',{}).get('segments',[]),
                limitations=['Risk is a policy category. It does not establish authenticity or speaker identity.',
                             'Model estimates are experimental. Shared features can lead to correlated errors.'])

