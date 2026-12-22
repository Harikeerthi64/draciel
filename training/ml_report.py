"""Offline evaluation report with inline ROC and confusion matrices."""
def render(out, primary, results, curves):
    names = {'logistic':'Logistic regression','forest':'Random forest','xgboost':'XGBoost','aasist':'AASIST'}
    html = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>ASVspoof LA | Detector comparison</title>
<style>body{font:16px/1.5 system-ui;color:#16304a;background:#f1f5f7;max-width:1060px;margin:4% auto;padding:2%}
section{background:white;border-radius:16px;padding:22px;margin:18px 0;overflow:auto}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:8px;border-bottom:1px solid #dce7ed;white-space:nowrap}
th:first-child,td:first-child{text-align:left}small{letter-spacing:.12em}
div{display:flex;gap:20px;flex-wrap:wrap}article{flex:1}svg{max-width:530px;width:100%}
.good{background:#d8f3ec}.bad{background:#ffebdf}h2{margin:0}</style>
<small>ASVSPOOF 2019 LA / EVALUATION</small><h1>Voice detector comparison</h1>
71,237 recordings · 7,355 genuine · 63,882 synthetic
<section><h2>Fixed development thresholds</h2><p>Synthetic is the positive class.
EER and ROC AUC summarize scores across thresholds. Lower EER and Brier scores are better.</p>"""
    html += f'<p>Phase 5 ML default: <b>{names[primary]}</b>. Classical models use 890 acoustic features.</p>'
    if 'aasist' in results:
        html += '<p>Pretrained AASIST uses the first 64,600 waveform samples with cyclic repetition for shorter recordings. Segment results are excluded.</p>'
    html += '<table><tr><th>Detector<th>Accuracy<th>Balanced<th>Precision<th>Recall<th>F1<th>ROC AUC<th>EER<th>Brier</tr>'
    for n,m in results.items():
        html += '<tr><td>'+names[n]+''.join(f'<td>{m[k]:.2%}' for k in
                ['accuracy','balanced_accuracy','precision','recall','f1','roc_auc','eer'])+f'<td>{m["brier"]:.4f}</tr>'
    html += '</table><p>The three classical ML calibrators increased Brier error on held-out data. Treat probabilities as experimental.</p></section><section><h2>Confusion matrices</h2>Rows show actual labels. Columns show predictions.<div>'
    for n,m in results.items():
        html += f"""<article><h3>{names[n]}</h3><table><tr><th>Actual<th>Genuine<th>Synthetic
        <tr><td>Genuine<td class=good>{m['tn']:,}<td class=bad>{m['fp']:,}
        <tr><td>Synthetic<td class=bad>{m['fn']:,}<td class=good>{m['tp']:,}</table>
        <p>False alarms {m['false_positive_rate']:.2%}<br>Missed synthetic {m['miss_rate']:.2%}</p></article>"""
    html += '</div></section><section><h2>ROC curves</h2><div><svg viewBox="0 0 500 490">'
    for i in range(5):
        u = i*100
        html += f'<path d="M60 {420-u}h400 M{60+u} 20v400" stroke="#c7d6dd"/><text x="8" y="{425-u}">{i/4:.0%}</text><text x="{47+u}" y="446">{i/4:.0%}</text>'
    html += '<path d="M60 420L460 20" stroke="#999" stroke-dasharray="5 6"/><text x="155" y="480">False positive rate</text>'
    legend = '<article><h3>True positive rate vs false positive rate</h3>'
    for (n,(fp,tp)),color in zip(curves.items(),['#1464b4','#b7490d','#008369','#7a39bb']):
        points = ' '.join(f'{60+400*x:.2f},{420-400*y:.2f}' for x,y in zip(fp,tp))
        html += f'<polyline points="{points}" stroke="{color}" fill="none" stroke-width="2"/>'
        legend += f'<p style="color:{color}">{names[n]}</p>'
    html += '</svg>'+legend+'</article></div></section>'
    (out/'comparison.html').write_text(html,encoding='utf8')
