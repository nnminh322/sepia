"""Portable, no JS dependencies. Regenerate after summarize.py."""
from summarize import *
rows=[[q['dataset'],int(q['run']),q['method'],int(q['seed']),int(q['step'])]+[round(float(q[k]),5) for k in ['end','ID','flat','arrival']] for q in read('steps.csv')]
template=r"""<!DOCTYPE html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Định tuyến khi thêm nhóm lớp</title>
<style>
*{box-sizing:border-box}body{background:#f5f6f3;color:#142f38;font:16px/1.55 -apple-system,system-ui,sans-serif;margin:auto;padding:4vw;max-width:1160px}
h1{font-size:clamp(26px,4vw,40px);letter-spacing:-1px;line-height:1.2;margin:.4em 0}p{max-width:850px}section{padding:20px;background:white;border:1px solid #dbe2df;border-radius:14px}label,small{font-size:14px;color:#43616b}
header{display:flex;gap:12px;flex-wrap:wrap;margin:20px 0}select{display:block;font:inherit;color:#143643;padding:8px;background:white;border:1px solid #a4bbbc;border-radius:6px}
svg{width:100%;display:block}button{background:#fff;border-radius:5px;border:1px solid #c7d5da;cursor:pointer;font:inherit;padding:4px 9px;margin:3px}button.on{border-color:currentColor;background:#f6f9fc;font-weight:bold}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;text-align:right;font-size:15px}td,th{padding:8px 4px;border-bottom:1px solid #e0e7e5}td:first-child,th:first-child{text-align:left}th{font-size:13px}tr.selected{background:#f4f9fa}
</style>
<small>CONTINUAL LEARNING　/　T5-LARGE　/　A–H</small>
<h1>Điều gì thay đổi khi thêm nhóm lớp?</h1>
<p>Mỗi bước thêm một head riêng. Các đường biểu diễn độ chính xác trên tập test đã mở. Chọn tên phương pháp để ẩn hoặc hiện đường tương ứng.</p>
<header><label>Dữ liệu<select id="ds"><option value="few">FewRel</option><option value="bank">BANKING77</option><option value="clinc">CLINC150</option></select></label>
<label>Đại lượng<select id="metric"><option value="5">Đúng nhãn sau head</option><option value="6">Đúng nhóm</option><option value="7">Dự đoán lớp trực tiếp</option><option value="8">Sau head trên nhóm vừa đến</option></select></label>
<label>Chuỗi<select id="stream"></select></label>
<label>Seed attention<select id="seed"><option value="-1">Trung bình</option><option>7</option><option>27</option><option>47</option></select></label></header>
<section><div id="choices"></div><svg viewBox="0 0 880 385" id="chart" role="img" aria-label="Độ chính xác theo bước"></svg>
<small id="note"></small>
<table><thead><tr><th>Phương pháp</th><th>Cuối (%)</th><th>So với B (điểm)</th></tr></thead><tbody id="tab"></tbody></table></section>
<p><small>H dùng đúng nhóm. G, J, JEnt và JPair xem lại train cũ. Đường H ở mục dự đoán trực tiếp biểu diễn head khi ép nhóm. Các điểm JEnt và JPair chỉ có ở bước cuối. Trong từng chuỗi, các phương pháp dùng cùng head. Tập lớp mở rộng nên độ dốc của đường không trực tiếp đo quên trên cùng mẫu cũ.</small></p>
<script>
const data=__DATA__, el=id=>document.getElementById(id),
names={A:'Mean + cosine',B:'Mean + OAS',C:'PCA theo lớp',D:'32 vị trí đầu',E:'Attention cố định',F:'Attention tuần tự',G:'Attention học chung',H:'Biết nhóm',J:'Logistic chung',Mark:'Bốn marker',Ent:'Trung bình hai span',Diff:'Hiệu hai span',Pair:'Nối hai span',JEnt:'Logistic trên trung bình',JPair:'Logistic trên hai span nối'},
colors=['#906600','#12629c','#6a6d1b','#7455b1','#db6112','#be3153','#723e7e','#656c7b','#12887e','#886442','#bb521a','#b13a93','#00754f','#c53504','#384068'];
let active=new Set(['B','E','F','H','J','Pair']);
function setRuns(){
 const d=el('ds').value,list=['Trung bình 5 chuỗi',...(d==='few'?[2021,2121,2221,2321,2421]:['SEQ* gốc','Xáo lớp 1','Xáo lớp 2','Xáo lớp 3','Xáo lớp 4',...(d==='clinc'?['Alphabet · turn3']:[])])];
 el('stream').innerHTML=list.map((v,i)=>'<option value="'+(i-1)+'">'+v+'</option>').join('');draw()
}
function toggle(k){active.has(k)?active.delete(k):active.add(k);draw()}
const fmt=x=>x.toFixed(2).replace('.',',');
function draw(){
 const ds=el('ds').value,r=+el('stream').value,sd=+el('seed').value,m=+el('metric').value;
 const q=data.filter(x=>x[0]===ds&&(r<0?x[1]<5:x[1]===r)&&(sd<0||x[3]<0||sd===x[3])),T=Math.max(...q.map(x=>x[4]));
 const vals={},last={},X=t=>56+798*(t-1)/(T-1),Y=v=>322-5.8*(v-50);
 let svg='',buttons='',table='';
 for(let i=50;i<=100;i+=10){svg+='<path d="M56 '+Y(i)+'H854" stroke="#e5eaeb"/><text x="44" text-anchor="end" y="'+(Y(i)+5)+'">'+i+'%</text>'}
 for(let i=1;i<=T;i++)svg+='<text x="'+X(i)+'" y="351" text-anchor="middle">'+i+'</text>';
 svg+='<text x="452" y="380" text-anchor="middle">Bước</text>';
 for(const [i,k] of Object.keys(names).entries()){
  const a=q.filter(x=>x[2]===k);if(!a.length)continue;
  const c=colors[i],on=active.has(k);
  buttons+='<button class="'+(on?'on':'')+'" style="color:'+c+'" onclick="toggle(\''+k+'\')" title="'+names[k]+'">'+k+'</button>';
  const pts=[];for(let t=1;t<=T;t++){
   const z=a.filter(x=>x[4]===t);if(!z.length)continue;
   const v=z.reduce((s,x)=>s+x[m],0)/z.length;last[k]=v;
   if(!on)continue;
   pts.push(X(t)+','+Y(v));
   svg+='<circle cx="'+X(t)+'" cy="'+Y(v)+'" r="4" fill="'+c+'"><title>'+k+' · bước '+t+' · '+fmt(v)+'%</title></circle>'
  }
  if(on)svg+='<polyline fill="none" stroke="'+c+'" stroke-width="2.5" points="'+pts.join(' ')+'"/>'
 }
 for(const k of Object.keys(last).sort((a,b)=>last[b]-last[a])){
  const d=last[k]-last.B;
  table+='<tr class="'+(active.has(k)?'selected':'')+'"><td><b>'+k+'</b>　'+names[k]+'</td><td>'+fmt(last[k])+'</td><td>'+(d>0?'+':'')+fmt(d)+'</td></tr>'
 }
 el('choices').innerHTML=buttons;el('chart').innerHTML=svg;el('tab').innerHTML=table;
 el('note').textContent=r<0?'Trung bình năm chuỗi. CLINC150 loại chuỗi alphabet bổ sung.':'Một chuỗi riêng. Các phương pháp cố định không phụ thuộc seed attention.'
}
el('ds').onchange=setRuns;for(const id of ['seed','metric','stream'])el(id).onchange=draw;setRuns()
</script></html>"""
(ROOT/'compare.html').write_text(template.replace('__DATA__',json.dumps(rows,separators=(',',':'))))
