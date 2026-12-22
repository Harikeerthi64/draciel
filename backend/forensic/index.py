"""Offline case index rendered from verified assessments."""
from html import escape


def title(value):
    return escape(value.replace('_',' ').capitalize())


def render(summary,reports):
    html = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Voice evidence | Assessment register</title>
<style>
body{font:16px/1.52 system-ui;color:#193449;background:#f2f5f7;margin:4% auto;padding:0 4%;max-width:1060px}
small{color:#526779;letter-spacing:.08em}h1{letter-spacing:-.035em;font-size:2.25rem;margin:.25em 0}
section,details{padding:20px 24px;background:white;border:1px solid #dae4e9;border-radius:12px;margin:14px 0;overflow:auto}
summary{cursor:pointer;font-weight:650}a{color:#145c86}p{max-width:90ch}
table{border-collapse:collapse;width:100%;font-size:.94rem;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:10px 8px;border-bottom:1px solid #e2eaee;white-space:nowrap}
code{overflow-wrap:anywhere}b{color:#115d53}.medium{color:#904f06}.high{color:#a43638}
@media print{details{break-inside:avoid}body{background:white}}
</style><small>VOICE DEEPFAKE ANALYSIS &nbsp; / &nbsp; PHASE 09</small>
<h1>Forensic assessment register</h1>"""
    html += f"{summary['case_count']} cases · {summary['distinct_recordings']} distinct audio files · {sum(c['runs'] for c in summary['cases'])} investigation runs"
    html += '<section><table><tr><th>Case<th>Recording<th>Assessment<th>Risk<th>Source hash<th>Record'
    details = ''
    for c in summary['cases']:
        label = title(c['example'])
        risk = c['synthetic_speech_risk']
        r = reports[c['example']]
        e = {v['ref']:v['data'] for v in r['findings'].values()}
        html += f"""<tr><td>{label}<td>{escape(c['filename'])}<td>{title(c['classification'])}
        <td><b class="{escape(risk)}">{title(risk)}</b><td>{title(c['source_check'])}
        <td><a href="{escape(c['file'])}">JSON</a>"""
        details += f"""<details><summary>{label} &nbsp; / &nbsp; {title(c['classification'])}</summary>
        <p>Case <code>{escape(c['case_id'])}</code><br>SHA-256 <code>{c['sha256']}</code></p>
        <p>{e['E01']['duration_seconds']:.3f} seconds · {e['E02']['speech_coverage']:.1%} detected speech · {c['runs']} investigation run(s)</p>
        <p>{' · '.join(escape(s.replace('_',' ')) for s in c['reasons'])}</p>
        <table><tr><th>Evidence<th>Detector<th>Prediction<th>Raw score<th>Cutoff<th>Synthetic estimate"""
        for key,name in zip(('E04','E05','E06','E07'),('Logistic regression','Random forest','XGBoost','AASIST')):
            m=e[key]
            details += f"""<tr><td>{key}<td>{name}<td>{title(m['prediction'])}<td>{m['raw_score']:.4f}
            <td>{m['raw_threshold']:.4f}<td>{m['synthetic_probability']:.3%}"""
        details += '</table><p>Selected fusion (E11) · '+title(r['interpretation']['reference_prediction'])+'</p>'
        details += '<p>AASIST windows (E07)<br>'+'<br>'.join(
            f"{s['start_seconds']:.4f}–{s['end_seconds']:.4f} s · {title(s['prediction'])}" for s in e['E07']['segments'])+'</p>'
        details += '<p>Investigation history</p>'
        for run in r['investigations']:
            details += '<p>'+' → '.join(title(t['agent'])+' ('+title(t['status'])+')' for t in run['trace'])+'</p>'
        details += '</details>'
    return html+"""</table></section>
<p>The saved upload repeats the synthetic recording. The controlled mixture tests segment disagreement.
A hash match confirms consistency with the supplied file. Risk categories are provisional and probability estimates are experimental.
Detector scores use different scales. The AASIST recording score uses the first window.</p>
<h2>Evidence by case</h2>"""+details+'</html>'
