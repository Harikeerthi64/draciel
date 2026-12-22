"""Standalone comparison with sortable metrics and attack-specific recall."""
import json
from training.train_fusion import OUT
import pandas as pd


def main():
    data = json.loads((OUT/'metrics.json').read_text())
    attacks = pd.read_csv(OUT/'attack_recall.csv',index_col=0).to_dict('index')
    review = json.loads((OUT/'review.json').read_text())
    names = ['Logistic regression','Random forest','XGBoost','AASIST','Logistic + AASIST',
             'Forest + AASIST','XGBoost + AASIST','Four-way average','Weighted average','Logistic stack']
    html = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Voice detection | Fusion comparison</title>
<style>body{max-width:1120px;margin:4% auto;background:#eef3f6;color:#16364a;font:16px/1.5 system-ui;padding:2%}
h1{font-size:2.3rem;line-height:1.1}section{background:white;padding:22px;border-radius:16px;margin:22px 0;overflow:auto}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{text-align:right;border-bottom:1px solid #dae3ec;padding:9px;white-space:nowrap}
th:first-child,td:first-child{text-align:left}select{font:inherit;padding:6px;color:inherit}
small{letter-spacing:.12em;color:#275775}b{color:#007363}h2{margin-top:0}tr.best{background:#dbf5eb}
.bar{height:10px;display:inline-block;border-radius:4px;background:#17766c}p{max-width:86ch}</style>
<small>ASVSPOOF 2019 LA &nbsp; / &nbsp; 71,237 EVALUATION TRIALS</small>
<h1>Individual detectors and fusion</h1>
<p>Compare four individual detectors and six fusion approaches. Synthetic speech is the positive class.
All cutoffs were fixed on development data. Lower EER and Brier scores are better.</p>
<section><h2>Performance</h2><label>Rank by <select id="metric"></select></label>
<table><thead><tr><th>Detector<th>Accuracy<th>Balanced<th>Recall<th>F1<th>ROC AUC<th>EER<th>Brier<th>False alarms<th>Misses</thead><tbody id="results"></tbody></table>
<p>The highlighted row leads on the selected metric. Logistic stacking was selected during development.
Pairwise averages give each detector 50%. The weighted blend assigns AASIST 40% and each ML detector 20%.</p></section>
<section><h2>Recall by attack</h2><label>Attack ID <select id="attack"></select></label>
<table><tbody id="bars"></tbody></table></section>
<section><h2>Disagreement review</h2>REVIEW_TEXT
<p>Only cases where all four detectors agreed with stacking were accepted. This simulation excludes additional quality and segment checks used for new uploads. Unanimous errors remain possible.</p></section>
<script>
const [data,attacks,names]=PLOT_DATA, ids=Object.keys(data);
const fields=['accuracy','balanced_accuracy','recall','f1','roc_auc','eer','brier','fp','fn'];
const menu=document.querySelector('#metric'),attack=document.querySelector('#attack');
for(const f of fields)menu.add(new Option(f.replace('_',' '),f));
for(const a of Object.keys(attacks))attack.add(new Option(a,a));
menu.value='eer';attack.value='A18';
const pct=x=>(x*100).toFixed(3)+'%';
function draw(){
const f=menu.value,sign=['eer','brier','fp','fn'].includes(f)?1:-1;
const order=[...ids].sort((a,b)=>sign*(data[a][f]-data[b][f]));
document.querySelector('#results').innerHTML=order.map((k,i)=>'<tr class="'+(i?'':'best')+'"><td>'+names[ids.indexOf(k)]+fields.map((m,j)=>'<td>'+(j<6?pct(data[k][m]):j===6?data[k][m].toFixed(4):data[k][m])).join('')+'</tr>').join('');
document.querySelector('#bars').innerHTML=order.map(k=>{
const x=attacks[attack.value][k+'_decision'];
return '<tr><td>'+names[ids.indexOf(k)]+'<td style="width:60%;text-align:left"><span class="bar" style="width:'+x*100+'%"></span><td>'+pct(x)+'</tr>'}).join('');
}
menu.onchange=attack.onchange=draw;draw();
</script>"""
    summary = (f"Review {review['reviewed']:,} trials. Coverage {review['coverage']:.2%}. "
               f"Error among accepted trials {review['selective_error']:.2%} ({review['accepted_errors']:,} errors).")
    (OUT/'comparison.html').write_text(html.replace('PLOT_DATA',json.dumps([data,attacks,names]))
        .replace('REVIEW_TEXT',summary),encoding='utf8')


if __name__ == '__main__':
    main()
