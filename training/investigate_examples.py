"""Run Phase 8 on the saved Phase 7 examples, without using ground truth."""
import json
from backend.agents.workflow import GRAPH, investigate
from backend.detectors.fusion import ROOT

OUT = ROOT/'experiments/phase8'
AUDIO = ROOT/'datasets/ASVspoof2019_LA/LA/ASVspoof2019_LA_eval/flac'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    cases = {name: ROOT/f'experiments/phase7/{name}.json' for name in ['genuine','synthetic','conflict']}
    duplicate = ROOT/'storage/evidence/d271f0c052014afea175725dd7dc398c.json'
    if duplicate.exists():
        cases['saved_upload'] = duplicate
    summary = []
    for name,path in cases.items():
        package = json.loads(path.read_text())
        source = AUDIO/'LA_E_8339197.flac' if name=='conflict' else None
        report = investigate(package, source=source)
        (OUT/f'{name}.json').write_text(json.dumps(report,indent=2,allow_nan=False))
        entry = dict(example=name,case_id=report['case_id'],filename=package['evidence']['E01']['filename'],
                     sha256=package['evidence']['E01']['sha256'],**report['decision'],
                     replay=report.get('replay',{}).get('status','not_requested'))
        summary.append(entry)
        print(name,entry['classification'],entry['synthetic_speech_risk'],entry['replay'])
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    (OUT/'workflow.mmd').write_text(GRAPH.get_graph().draw_mermaid())


if __name__=='__main__':
    main()
