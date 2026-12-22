"""Generate strict Ollama explanations for the Phase 9 register."""
from html import escape
import json
from pathlib import Path

from backend.generative_ai.explanation import explain,require

ROOT=Path(__file__).resolve().parents[1]/'experiments'
SOURCE=ROOT/'phase9'
OUT=ROOT/'phase10'


def render(results):
    html="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Voice evidence | Explanations</title>
<style>body{background:#edf3f4;color:#133244;font:16px/1.58 system-ui;max-width:900px;margin:4% auto;padding:0 3%}
article{padding:2rem;background:white;border-radius:16px;margin:22px 0}h1,h2{line-height:1.2;letter-spacing:-.03em}
small{color:#456476;letter-spacing:.08em}a{color:#176780}nav{display:flex;flex-wrap:wrap;gap:1em}
summary{cursor:pointer;font-weight:650}b{color:#07635a}li{margin-bottom:10px}code{font-size:14px;overflow-wrap:anywhere}
.high{color:#ac3030}.medium{color:#975300}aside{padding:1em;border-left:4px solid #357586;background:#eef6fa}
@media print{article{break-before:page}}</style><small>VOICE FORENSICS / PHASE 10</small>
<h1>Evidence-grounded explanations</h1>
<p>Five cases cover four distinct recordings. The saved upload repeats the synthetic example.
The controlled mixture tests disagreement across windows.</p><nav>"""
    for k in results:
        html+=f'<a href="#{k}">{k.replace("_"," ").title()}</a>'
    html+='</nav>'
    for k,r in results.items():
        risk=escape(r['synthetic_speech_risk'])
        html+=f"""<article id="{k}"><small>{k.replace('_',' ').upper()} / {escape(r['generation']['mode'].upper())}</small>
        <h2>{escape(r['classification'].replace('_',' ').capitalize())} · <b class="{risk}">{risk.capitalize()} risk</b></h2>
        <p>{escape(r['summary'])}</p><aside>{escape(r['risk_explanation'])}</aside>
        <h3>Technical explanation</h3><p>{escape(r['technical'])}</p>
        <code>Sources {' · '.join(r['prose_refs'])}</code><h3>Evidence</h3><ul>"""
        for item in r['evidence']:
            html+=f"<li>{escape(item['text'])} <code>[{', '.join(item['refs'])}]</code></li>"
        html+='</ul>'
        if r['detector_estimates']:
            html+='<details><summary>Individual synthetic probability estimates</summary>'
            for m in r['detector_estimates']:
                value=m['estimate']
                estimate='&gt;99.99%' if value>.9999 else '&lt;0.01%' if value<.0001 else f'{value:.2%}'
                html+=f"<p>{m['model']} [{m['ref']}] · {estimate} · {m['prediction']}</p>"
            html+='<p>Each detector uses its own threshold. These values are experimental.</p></details>'
        if len(r['segments'])>1:
            html+='<h3>Window predictions [E07]</h3>'
            for s in r['segments']:
                html+=f"<p>{s['start_seconds']:.4f}–{s['end_seconds']:.4f} s · {escape(s['prediction'])}</p>"
        html+=f"""<p>{escape(' '.join(r['limitations']))}</p>
        <a href="{k}.json">Explanation JSON</a> · <a href="../phase9/{k}.json">Forensic assessment</a></article>"""
    return html+'</html>'


def main():
    OUT.mkdir(exist_ok=True)
    results={}
    for item in json.loads((SOURCE/'summary.json').read_text())['cases']:
        key=item['example']
        require(key in ('genuine','synthetic','conflict','controlled','saved_upload'),'Unknown case')
        report=json.loads((SOURCE/(key+'.json')).read_text(encoding='utf8'))
        require(item['assessment_sha256']==report['assessment_sha256'] and
                item['case_id']==report['case_id'],'Register mismatch')
        result=explain(report,require_ollama=True)
        results[key]=result
        (OUT/(key+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
        print(key,result['summary'],result['technical'],flush=True)
    (OUT/'index.html').write_text(render(results),encoding='utf8')


if __name__=='__main__':
    main()
