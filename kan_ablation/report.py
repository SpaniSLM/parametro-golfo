"""Informe autocontenido con datos originales y diferencias por lengua."""

import json
from pathlib import Path

ROOT = Path("resultados/kan_ablation")
HTML = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Minigolfo · SplineKAN v1</title>
<style>
body{font:14px var(--font-sans,system-ui);color:var(--foreground,inherit);margin:0}
header,aside{display:flex;gap:12px;flex-wrap:wrap;justify-content:space-between;align-items:center}
select{font:inherit;color:inherit;background:var(--background,white);border:1px solid var(--border,#bbb);border-radius:6px;padding:5px}
svg{width:100%;height:220px;display:block}text{fill:currentColor;font:12px var(--font-sans,system-ui)}
section{overflow-x:auto}table{border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%;font-size:13px}
th,td{text-align:right;padding:5px 6px;white-space:nowrap}th:first-child,td:first-child{text-align:left}
tbody{border-top:1px solid var(--border,#bbb)}tr:last-child{font-weight:600}
p{font-size:13px;line-height:1.45}aside{justify-content:center;gap:18px}i{display:inline-block;width:10px;height:10px;margin-right:5px;border-radius:50%}
</style>
<header><b>Δ BPB · SplineKAN minus control</b>
<select aria-label="Score" id="metric"><option value="weighted">Weighted</option><option value="es">ES</option><option value="ca">CA</option><option value="gl">GL</option><option value="eu">EU</option></select></header>
<p>Below zero favors SplineKAN. Each checkpoint uses the same fraction of the training FLOP budget.</p>
<svg id="plot" role="img" aria-label="BPB deltas by checkpoint"></svg>
<aside id="key"></aside>
<p><b>Full exam · 600 documents</b> &nbsp; Lower BPB is better. GPT checkpoints use fractions of the token budget.</p>
<section><table id="scores"><thead><tr><th>Cut</th><th>Model</th><th>ES</th><th>CA</th><th>GL</th><th>EU</th><th>Weighted</th></tr></thead></table></section>
<script>
const data=Object.values(DATA_JSON), cuts=[10,25,50,75,100], labels={gpt:'GPT-98M',relu2:'ReLU²',swiglu:'SwiGLU',kan:'SplineKAN'},
colors=['var(--chart-1,#1366bf)','var(--chart-2,#bf6313)'],controls=['relu2','swiglu'];
const el=id=>document.getElementById(id);
el('key').innerHTML=controls.map((k,j)=>`<span><i style="background:${colors[j]}"></i>KAN − ${labels[k]}</span>`).join('');
data.forEach((row,i)=>{
 const body=el('scores').createTBody();
 for(const [k,name] of Object.entries(labels)){
 const r=body.insertRow();
 for(const t of [k==='gpt'?cuts[i]+'%':'',name,...['es','ca','gl','eu','weighted'].map(l=>row[k][l].toFixed(6))])r.insertCell().textContent=t;
 }
});
function draw(){
 const w=el('plot').clientWidth, metric=el('metric').value,
 vals=controls.map(k=>data.map(r=>r['kan_minus_'+k][metric])),
 lo=Math.min(0,...vals.flat()),hi=Math.max(0,...vals.flat()),span=hi-lo||.001,
 x=i=>65+(w-90)*(cuts[i]-10)/90, y=v=>20+164*(hi-v)/span;
 let s='';
 for(const v of new Set([hi,lo,0,(hi+lo)/2])){
 if(v!==0 && Math.abs(y(v)-y(0))<16)continue;
 s+=`<path d="M60 ${y(v)}H${w-18}" stroke="currentColor" opacity="${v===0?.65:.16}"/><text x="54" text-anchor="end" y="${y(v)+4}">${v.toFixed(4)}</text>`;
 }
 cuts.forEach((c,i)=>s+=`<text x="${x(i)}" y="209" text-anchor="middle">${c}%</text>`);
 vals.forEach((vs,j)=>{
 s+=`<polyline points="${vs.map((v,i)=>x(i)+','+y(v)).join(' ')}" fill="none" stroke="${colors[j]}" stroke-width="2.5"/>`;
 vs.forEach((v,i)=>s+=`<circle cx="${x(i)}" cy="${y(v)}" r="4" fill="${colors[j]}"><title>${cuts[i]}% · KAN − ${labels[controls[j]]} · ${v.toFixed(9)}</title></circle>`);
 });
 el('plot').innerHTML=s;
}
el('metric').onchange=draw; window.addEventListener('resize',draw);draw();
</script></html>"""


if __name__ == "__main__":
    data = json.loads((ROOT / "comparison.json").read_text())
    (ROOT / "comparison.html").write_text(HTML.replace("DATA_JSON", json.dumps(data)))
