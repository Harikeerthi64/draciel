"""Local rule-driven investigation with three LangGraph agents."""
from datetime import datetime, timezone
import operator
from typing import Annotated, TypedDict

from langgraph.graph import StateGraph, START, END

from .tools import inspect_package, cross_check, recheck


class State(TypedDict, total=False):
    package: dict
    source: str | None
    analysis: dict
    validation: dict
    replay: dict
    decision: dict
    trace: Annotated[list,operator.add]


def checked(tool, *args):
    try:
        return tool(*args)
    except (KeyError, TypeError, ValueError, IndexError, AttributeError, OverflowError,
            OSError, RuntimeError, ZeroDivisionError) as exc:
        return dict(status='unverified',issue=f'{type(exc).__name__}: {exc}')


def event(agent, tools, result):
    return [dict(agent=agent, tools=tools, status=result['status'],
                 timestamp=datetime.now(timezone.utc).isoformat())]


def evidence_analysis(state):
    result = checked(inspect_package,state['package'])
    return dict(analysis=result,trace=event('evidence_analysis',['inspect_package'],result))


def cross_validation(state):
    if state['analysis']['status']!='ok':
        result,tools = dict(status='skipped'),[]
    else:
        result,tools = checked(cross_check,state['package']),['cross_check']
    return dict(validation=result,trace=event('cross_validation',tools,result))


def route(state):
    v = state['validation']
    return 'recheck' if v['status']=='verified' and v['reasons'] else 'risk_assessment'


def additional_investigation(state):
    result = checked(recheck,state['package'],state.get('source'))
    return dict(replay=result,trace=event('cross_validation',['recheck'],result))


def risk_assessment(state):
    a,v = state['analysis'],state['validation']
    replay = state.get('replay',{})
    refs = list(dict.fromkeys(a.get('refs',[])+v.get('refs',[])))
    label,risk = 'inconclusive','undetermined'
    if a['status']=='insufficient_quality':
        label,reasons = 'insufficient_quality',a['flags']
    elif v['status']!='verified':
        reasons = [a.get('issue') or v.get('issue','Evidence could not be verified')]
    elif 'recording_prediction' in v:
        reasons = list(v['reasons'])
        if reasons and replay.get('status') != 'reproduced':
            reasons.append('recording_replay_unverified')
        else:
            label = 'likely_' + v['recording_prediction']
            risk = 'medium' if reasons else ('high' if label=='likely_synthetic' else 'low')
            method = 'Limited-bandwidth call model' if v.get('recording_method')=='call' else 'Full-recording fusion'
            reasons.insert(0, method+' favored '+v['recording_prediction']+' speech')
    elif v['reasons']:
        reasons = list(v['reasons'])
        risk = 'medium'
        if replay['status']!='reproduced':
            reasons.append(replay.get('issue',replay['status']))
            if replay['status']!='source_unavailable':
                risk = 'undetermined'
    elif v['synthetic_votes']==4:
        label,risk,reasons = 'likely_synthetic','high',['All four detectors and selected fusion support synthetic speech']
    else:
        label,risk,reasons = 'likely_genuine','low',['All four detectors and selected fusion support genuine speech']
    result = dict(status='review' if risk in ('medium','undetermined') else 'assessed',
                  classification=label,synthetic_speech_risk=risk,reasons=reasons,evidence_refs=refs)
    rule = 'risk_rules_v2' if 'recording_prediction' in v else 'risk_rules_v1'
    return dict(decision=result,trace=event('risk_assessment',[rule],result))


def build_graph():
    graph = StateGraph(State)
    graph.add_node('evidence_analysis',evidence_analysis)
    graph.add_node('cross_validation',cross_validation)
    graph.add_node('recheck',additional_investigation)
    graph.add_node('risk_assessment',risk_assessment)
    graph.add_edge(START,'evidence_analysis')
    graph.add_edge('evidence_analysis','cross_validation')
    graph.add_conditional_edges('cross_validation',route,['recheck','risk_assessment'])
    graph.add_edge('recheck','risk_assessment')
    graph.add_edge('risk_assessment',END)
    return graph.compile()


GRAPH = build_graph()


def investigate(package, *, source=None):
    if not isinstance(package,dict):
        raise ValueError('Expected an evidence package object')
    state = GRAPH.invoke(dict(package=package,source=str(source) if source else None),
                         config={'recursion_limit':8})
    return dict(case_id=package.get('case_id'),policy='voice-risk-v2' if 'E12' in package.get('evidence',{}) else 'voice-risk-v1',
                **{k:state[k] for k in ('analysis','validation','replay','decision','trace') if k in state},
                limitations=['Risk is a rule-based category, not a probability or proof of authenticity.',
                             'Agreement can be wrong. Fusion and replay reuse the same detectors.',
                             'Source audio is verified only when replay reports hash_verified.'])

