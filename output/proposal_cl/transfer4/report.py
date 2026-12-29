from analysis import *
def fmt(v):
    if v=='':return '–'
    return f'{float(v):.2f}'.replace('.',',').replace('-','−')
def sign(v):
    return ('+' if float(v)>0 else '')+fmt(v)
names=dict(amazon='Yelp → Amazon',rte='MNLI → RTE',cb='MNLI → CB',yelp='IMDb → Yelp')
titles=dict(ind='Độc lập',related='Cùng họ',shuffle='Xáo',other='Khác họ',direct_related='Trực tiếp',head='Head',base_head='Head T5',shuffle_head='Head xáo',scores='Chỉ điểm',linear='Linear',base_linear='Linear T5',shuffle_linear='Linear xáo',direct_base='T5',direct_shuffle='Xáo trực tiếp',direct_other='Khác họ trực tiếp')
def key(r):return r['t'],int(r['n']),int(r['k']),r['scope']
def render():
    rows=tab(P/'results.csv')
    data={(*key(r),r['arm']):r for r in rows}
    delta={(*key(r),r['a'],r['b'],r['metric']):r for r in tab(P/'deltas.csv')}
    runs={(*key(r),r['arm'],int(r['draw']),int(r['seed'])):r for r in tab(P/'per_run.csv')}
    lines=[]
    def line(s=''):lines.append(s+'\n')
    def table(h,rr):
        line('| '+' | '.join(h)+' |');line('|:--|'+'--:|'*(len(h)-1))
        for row in rr:line('| '+' | '.join(map(str,row))+' |')
        line()
    def main(t):return (t,128,32,'full')
    def curve(t,n,k):return (t,n,k,'common')
    def wide(aa,col='forced'):
        table(['Cặp']+[titles[a] for a in aa],[[names[t]]+[fmt(data[*main(t),a][col]) for a in aa] for t in tasks])
    def long(keys,labels,aa,col='forced'):
        table(['Mốc']+[titles[a] for a in aa],[[v]+[fmt(data[*g,a][col]) for a in aa] for v,g in zip(labels,keys)])
    line('# Kết quả chi tiết theo ngân sách mẫu\n')
    line('Điểm % trung bình trên hai lượt rút × hai seed. [Giao thức](protocol.md) · [CSV từng lượt](per_run.csv) · [Chênh lệch theo cặp](deltas.csv). Nguồn cùng họ chỉ định trước. Xáo là hoán vị nhãn theo mẫu ở nguồn. Head là nguồn đúng đóng băng kèm lớp đầu ra residual.\n')
    line('## 1. Buộc chọn trên toàn bộ test ở 128 câu, 32 bước\n')
    wide(arms+['direct_related','head','base_head','shuffle_head'])
    line('Bốn cặp có số lớp, ánh xạ đáp án và mức trần khác nhau. WiC → CB chỉ là đối chứng ngoại tuyến. Chỉ sử dụng cột cùng họ trừ từng đối chứng để quyết định theo review.\n')
    line('### Chênh lệch ghép cặp, đơn vị điểm phần trăm\n')
    line('Khoảng 95% chỉ bootstrap theo câu sau khi lấy trung bình bốn tổ hợp trên từng câu. Cột thắng/hòa/thua đếm theo tổ hợp. Bốn tổ hợp có dùng chung dữ liệu.\n')
    def contrast(g,a,b):
        r=delta[*g,a,b,'forced'];w=int(r['positive']);tie=int(r['tie'])
        return [names[g[0]],titles[a]+' − '+titles[b],sign(r['delta']),f"[{sign(r['lo'])} đến {sign(r['hi'])}]",f'{w}/{tie}/{4-w-tie}',sign(r['minimum']),sign(r['maximum'])]
    h=['Cặp','Hiệu','Trung bình','Khoảng theo câu','Thắng/hòa/thua','Min','Max']
    table(h,[contrast(main(t),'related',b) for t in tasks for b in ['ind','shuffle','other','head','direct_related']])
    line('## 2. Bước 0 và lớp đầu ra\n')
    line('Mỗi nguồn chỉ có hai checkpoint trước khi thấy dữ liệu đích. T5 dùng chung. AUC là trung bình theo cặp lớp. Forced ở bước 0 đã cung cấp danh sách nhãn đích.\n')
    table(['Cặp','Nguồn','Greedy','Ngoài bộ','Forced','AUC','NLL bộ nhãn','NLL có điều kiện'],[[names[t],titles[a]]+[fmt(data[*main(t),a][q]) for q in ['greedy','invalid','forced','auc','format_nll','cond_nll']] for t in tasks for a in ['direct_base','direct_related','direct_shuffle','direct_other']])
    line('### Cùng một quy tắc học đầu ra trên các mô hình khác nhau ở 128 mẫu\n')
    wide(['head','scores','shuffle_head','base_head','linear','shuffle_linear','base_linear'])
    table(h,[contrast(main(t),a,b) for t in tasks for a,b in [('head','base_head'),('head','shuffle_head'),('head','scores'),('linear','base_linear'),('linear','shuffle_linear')]])
    line('## 3. Độ chính xác khi sinh và định tuyến tại thời điểm task đến\n')
    table(['Cặp','Nhánh','Greedy','Ngoài bộ','Forced','Route đúng','Sinh sau route','NLL bộ nhãn','NLL có điều kiện'],[[names[t],titles[a]]+[fmt(data[*main(t),a][q]) for q in ['greedy','invalid','forced','route','routed_emit','format_nll','cond_nll']] for t in tasks for a in arms])
    line('### Độ chính xác Mahalanobis theo số mẫu đích, tính trên tất cả câu test\n')
    routes=tab(P/'routes.csv')
    table(['Cặp','16','32','64','128'],[[names[t]]+[fmt(100*mean([r['pred']==t for r in routes if r['t']==t and int(r['n'])==n])) for n in [16,32,64,128]] for t in tasks])
    line('## 4. Đường học trên cùng tập con test\n')
    line('96 câu mỗi task, riêng CB 56. Mốc 128/32 ở đây dùng cùng các câu với mốc nhỏ, nên có thể khác bảng 1. Mỗi dòng ghi số mẫu / số bước. So 32/8 với 64/8 giữ số bước. So 64/8 với 64/16 giữ số mẫu. Head chỉ phụ thuộc số mẫu.\n')
    for t in tasks:
        line('### '+names[t]+'\n')
        keys=[curve(t,n,k) for n,k in stages];labels=[f'{n}/{k}' for n,k in stages]
        for title,metric,aa in [('Buộc chọn','forced',arms+['direct_related','head','base_head','shuffle_head']),('Greedy khớp chuỗi chuẩn','greedy',arms),('Ngoài bộ nhãn','invalid',arms),('NLL bộ nhãn','format_nll',arms),('NLL có điều kiện','cond_nll',arms+['head','base_head'])]:
            line('**'+title+'**\n');long(keys,labels,aa,metric)
    line('## 5. Từng tổ hợp ở 128/32, forced toàn bộ test\n')
    aa=arms+['head','base_head','shuffle_head']
    table(['Cặp','Lượt rút','Seed']+[titles[a] for a in aa],[[names[t],i,s]+[fmt(runs[*main(t),a,i,s]['forced']) for a in aa] for t,i,s in itertools.product(tasks,draws,seeds)])
    line('## 6. Kiểm tra hoán vị\n')
    line('Số y giữ nguyên khi xáo trên 128 câu. Giữ histogram nên xác suất trùng tăng khi ít lớp hoặc phân bố lệch.\n')
    table(['Nguồn','Seed 7','Seed 27'],[[t]+[json.loads((P/f'shuffle_{t}_{s}.json').read_text())['same'] for s in seeds] for t in ['mnli','yelp','imdb']])
    series=['related','head','ind','shuffle','other','direct_related']
    plot=[[[round(float(data[*curve(t,n,k),a]['forced']),2) for n,k in stages] for a in series] for t in tasks]
    (P/'figure_data.json').write_text(json.dumps(plot,separators=(',',':')))
    (P/'tables.md').write_text(''.join(lines))
if __name__=='__main__':render()
