"""Rebuild the example assessments using explicitly mapped sources."""
import json
from backend.forensic.assessment import assess, load, save
from backend.forensic.index import render
from backend.detectors.fusion import ROOT

OUT = ROOT/'experiments/phase9'
P7 = ROOT/'experiments/phase7'
P8 = ROOT/'experiments/phase8'
AUDIO = ROOT/'datasets/ASVspoof2019_LA/LA/ASVspoof2019_LA_eval/flac'


def main():
    examples = {
        'genuine':(P7/'genuine.json',P8/'genuine.json',AUDIO/'LA_E_4581379.flac'),
        'synthetic':(P7/'synthetic.json',P8/'synthetic.json',AUDIO/'LA_E_2834763.flac'),
        'conflict':(P7/'conflict.json',P8/'conflict.json',AUDIO/'LA_E_8339197.flac'),
        'controlled':(P8/'controlled_evidence.json',P8/'controlled_investigation.json',P8/'controlled_mixture.wav')}
    upload = ROOT/'storage/evidence/d271f0c052014afea175725dd7dc398c.json'
    if upload.exists() and (P8/'saved_upload.json').exists():
        examples['saved_upload'] = (upload,P8/'saved_upload.json',AUDIO/'LA_E_2834763.flac')
    extra = ROOT/'storage/investigations/77659ff95f9b44d9a67679947efc42aa.json'
    reports = {}
    for key,(evidence,investigation,source) in examples.items():
        pkg = load(evidence)
        more = [load(extra)] if key=='conflict' and extra.exists() else []
        reports[key] = assess(pkg,load(investigation),source=source,additional_runs=more)
    seen = {}
    cases = []
    for key,r in reports.items():
        save(r,OUT/(key+'.json'))
        sha = r['integrity']['expected_sha256']
        cases.append(dict(example=key,case_id=r['case_id'],file=key+'.json',
                          filename=r['findings']['recording']['data']['filename'],
                          source_check=r['integrity']['source_check'],sha256=sha,
                          duplicate_audio_of=seen.get(sha),runs=len(r['investigations']),
                          assessment_sha256=r['assessment_sha256'],**r['decision']))
        seen.setdefault(sha,key)
        print(key,r['decision']['classification'],r['decision']['synthetic_speech_risk'],len(r['investigations']))
    summary = dict(case_count=len(cases),distinct_recordings=len(seen),cases=cases)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    (OUT/'index.html').write_text(render(summary,reports),encoding='utf8')


if __name__=='__main__':
    main()
