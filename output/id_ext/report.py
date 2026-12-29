from check import read,H,main
import json
main()
p={}
for d in ['wnut','mams']:
    rows=read(d+'_results')+read(d+'_prompt_results')+read(d+'_sig')
    rows=[q for q in rows if q['fit']=='seen' and q['view']!='single' and q['view']!='single_alias' or q['fit']=='train_single' and q['view'].startswith('single')]
    p[d]={}
    for q in rows:
        model=q['feature']+'_'+q['rule']
        p[d].setdefault(q['view'],{})[model]=[round(float(q[k]),4) for k in ['accuracy','pair_both','macro']]
html="""<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Nhận diện yêu cầu · T5-Large</title>
<style>
body{font:16px/1.55 -apple-system,system-ui,sans-serif;margin:0 auto;max-width:1020px;padding:3.6vw;color:#172e36;background:#f8f8f5}
small,footer{color:#496066}h1{font-size:clamp(26px,4vw,42px);line-height:1.15;letter-spacing:-.03em;margin:12px 0}
h2{font-size:19px;margin:0 0 15px}.sub{max-width:810px}section{background:white;border:1px solid #dbe2e0;padding:22px;margin:18px 0;border-radius:14px}
select{background:#fff;font:inherit;padding:8px;border:1px solid #adbfbe;border-radius:7px;max-width:100%}label{font-size:14px;display:inline-grid;gap:3px;margin:7px 16px 7px 0}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:8px 4px;text-align:left;border-top:1px solid #e1e9e7}
th{font-size:14px}td:first-child{width:42%}.p{background:#edf2ef;height:12px;border-radius:4px}.p i{display:block;height:100%;background:#557e91;border-radius:4px}
.h i{background:#138267}.c{font-size:15px;display:grid;align-items:center;grid-template-columns:1fr 54px;gap:7px;text-align:right}
@media(max-width:580px){.c{display:block}section{padding:10px}td{font-size:13px}.p{height:6px}}
</style>
<small>SIGROUTE · T5-LARGE · PHÂN TÍCH NHẬN DIỆN TASK</small>
<h1>Khi hai yêu cầu dùng cùng một văn bản</h1>
<p class="sub">Mỗi văn bản có hai yêu cầu với đáp án khác nhau. Router chọn một trong 7 khía cạnh trên MAMS hoặc 6 loại thực thể trên WNUT. Mỗi truy vấn được chấm độc lập.</p>
<section><label>Điều kiện<select id="v"><option value="new">Hai tên, khung mới</option><option value="seen">Hai tên, khung đã học</option><option value="reverse">Khung mới, đổi vị trí mục tiêu</option><option value="repeat">Lặp nội dung bốn lần</option><option value="alias">Hai tên, đổi cách gọi</option><option value="single">Một tên khi học và khi chấm</option><option value="single_alias">Một tên, đổi cách gọi</option></select></label>
<label>Thước đo<select id="m"><option>Đúng ID (%)</option><option>Đúng cả cặp (%)</option><option>Trung bình đều theo ID (%)</option></select></label>
<p id="caption"></p><table><thead><tr><th>Đặc trưng và bộ đọc</th><th>MAMS</th><th>WNUT-17</th></tr></thead><tbody id="out"></tbody></table>
<p><small>Hai cột cùng thang từ 0 đến 100. Các dòng không ghi bộ đọc dùng Mahalanobis một tâm. Màu xanh lá chỉ các vị trí instruction sau khi encoder đã xử lý cả câu. Các điều kiện một tên dùng bộ fit riêng, không có điểm SigRoute.</small></p></section>
<section><h2>Khi thêm một ID cạnh tranh</h2>
<p>Giữ nguyên truy vấn hai tên khung mới và covariance của ba ID cũ. Thêm một ID không được nhắc hoặc ID được nhắc nhưng phải bỏ qua. Các con số là độ chính xác ID cũ, trung bình qua mọi cấu hình đủ điều kiện.</p>
<table><thead><tr><th>Trích đặc trưng</th><th>Trước</th><th>Không nhắc</th><th>Có nhắc</th></tr></thead><tbody>COMPETITION</tbody></table></section>
<footer>295 cặp MAMS và 300 cặp WNUT-17. Nhãn từ dữ liệu thật, chỉ dẫn do nhóm thí nghiệm xây dựng. Đây là điểm routing trên phép thử bổ sung, không phải điểm chuẩn ABSA, NER hoặc EM của LoRA.</footer>
<script>
const scores=DATA;
const labels={instruction_tfidf:'TF-IDF trên instruction',all0_maha:'Lookup toàn câu',all24_cosine:'Toàn câu · cosine',all24_sub8:'Toàn câu · subspace 8',all24_sig:'Toàn câu · SigRoute',all24_ridge:'Toàn câu · ridge',all24_maha:'Toàn câu · tầng 24',body24_maha:'Phần sau instruction · tầng 24',prompt24_maha:'Chỉ đưa instruction vào T5',head12_maha:'Vùng instruction · tầng 12',head18_maha:'Vùng instruction · tầng 18',head24_maha:'Vùng instruction · tầng 24'};
const byId=id=>document.getElementById(id), v=byId('v'),m=byId('m');
function paint(){
 const val=v.value,idx=m.selectedIndex;
 byId('caption').textContent=val.startsWith('single')?'Học từ 600 văn bản với câu hỏi nêu một mục tiêu.':'Học từ 600 văn bản với câu hỏi nêu hai mục tiêu, một mục tiêu bị loại.';
 byId('out').innerHTML=Object.keys(labels).filter(k=>k in scores.mams[val]).map(k=>'<tr><td>'+labels[k]+'</td>'+['mams','wnut'].map(d=>{
 const z=scores[d][val][k][idx];return '<td><div class="c"><div class="p '+(k.startsWith('head')?'h':'')+'"><i style="width:'+z+'%"></i></div>'+z.toFixed(2).replace('.',',')+'</div></td>'}).join('')+'</tr>').join('')
}
v.onchange=m.onchange=paint;paint()
</script></html>"""
comp=''
for d in ['mams','wnut']:
    for k,tag in [('all24','toàn câu'),('head24','vùng instruction')]:
        a={r['competitor']:r for r in read(d+'_competition') if r['metric']=='fixed' and r['feature']==k}
        v=[a['named']['before'],a['unmentioned']['after'],a['named']['after']]
        comp+='<tr><td>'+d.upper()+' · '+tag+'</td>'+''.join('<td>'+format(float(z),'.2f').replace('.',',')+'</td>' for z in v)+'</tr>'
(H/'compare.html').write_text(html.replace('COMPETITION',comp).replace('=DATA;', '='+json.dumps(p)+';'))
