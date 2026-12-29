"""Supplementary paired tests. All resampling is by test item, conditional on these runs."""
from analysis import *
from report import fmt,sign,names
from itertools import product
def contrast(x,y):
    d=np.array(x,float)-np.array(y,float)
    assert d.shape[0]==4 and d.shape[1] in (56,96,192)
    m=d.shape[1];rng=np.random.default_rng(27109+m)
    w=rng.multinomial(m,np.full(m,1/m),10000)/m
    lo,hi=np.percentile(w@d.mean(axis=0),[2.5,97.5])
    return dict(delta=d.mean(),lo=lo,hi=hi,positive=sum(d.mean(1)>0),tie=sum(d.mean(1)==0))
def supplemental():
    notes=[];probes=[];diff=[];early=[]
    measures=['pre_forced','post_forced','pre_linear','unchanged_linear','post_linear','pre_head','post_head']
    for t in tasks:
        meta=design['targets'][t]
        vals=collections.defaultdict(list)
        for i,s in product(draws,seeds):
            with np.load(P/'probe'/f'{t}-{i}-{s}.npz') as a:
                ref=json.loads((P/'runs'/f'{t}-{i}-{s}-related.json').read_text())
                ckpt=next(r for r in ref['stages'] if (r['n'],r['k'])==(64,16))
                assert a['sha'].item()==ckpt['weights']
                assert list(a['idx'])==meta['test'] and list(a['train'])==meta['draws'][i]['idx'][64:]
                base=load(f'direct-{t}-{s}-related')
                y=base['y']
                np.testing.assert_array_equal(a['y'],y)
                np.testing.assert_array_equal(a['pre_forced'],base['forced'])
                for m in measures:vals[m].append((a[m]==y)*100.)
                probes.append(dict(t=t,draw=i,seed=s,**{m:mean(vals[m][-1]) for m in measures}))
                for k,pattern,field in [('warm16',f'{t}-{i}-{s}-related-16-4','forced'),('ind128',f'{t}-{i}-{s}-ind-128-32','forced'),('head16',f'head-{t}-{i}-{s}-16','head'),('zero',f'direct-{t}-{s}-related','forced')]:
                    z=load(pattern)
                    assert list(z['idx'][:96])==meta['test'][:96]
                    vals[k].append(100.*(z[field][:96]==y[:96]))
        for a,b in [('post_linear','pre_linear'),('unchanged_linear','pre_linear'),('post_linear','unchanged_linear'),('post_head','pre_head'),('post_forced','pre_forced')]:
            diff.append(dict(t=t,a=a,b=b,**contrast(vals[a],vals[b])))
        for a,b in [('warm16','ind128'),('head16','ind128'),('zero','ind128'),('warm16','zero'),('head16','zero')]:
            early.append(dict(t=t,a=a,b=b,avg_a=mean(vals[a]),avg_b=mean(vals[b]),**contrast(vals[a],vals[b])))
        notes.append('| '+names[t]+' | '+' | '.join(fmt(mean(vals[m])) for m in measures)+' |')
    store('probe',probes);store('probe_deltas',diff);store('fewshot',early)
    rep=['# Đọc cùng một biểu diễn trước và sau cập nhật LoRA','',
      'Phân tích thăm dò, tách khỏi tiêu chí chính. Trước là nguồn thật ở bước 0. Sau là bản sao của nguồn đó đã học 16 bước trên 64 câu đầu của task đích. Giữ cố định backbone. Mỗi head chỉ được học trên 64 câu cuối, hoàn toàn tách khỏi 64 câu đầu. Test gồm 192 câu, riêng CB 56. Mỗi số là accuracy trung bình của hai lượt rút × hai seed, đơn vị %.','',
      'Forced dùng điểm nhãn của mô hình, không học head. Linear chỉ đọc trạng thái đầu decoder. Cột giữ nguyên áp trọng số và bias của linear cũ lên trạng thái mới. Linear sau khớp lại trên đúng 64 câu cuối với cùng fold CV. Residual còn nhận thêm điểm nhãn.','',
      '| Cặp | Forced trước | Forced sau | Linear trước | Giữ nguyên | Linear sau | Residual trước | Residual sau |',
      '|:--|--:|--:|--:|--:|--:|--:|--:|',*notes,'',
      '## Chênh lệch ghép cặp','',
      'Khoảng 95% chỉ theo câu test, lấy trung bình bốn tổ hợp trước khi bootstrap. Thắng/hòa/thua đếm theo tổ hợp.','',
      '| Cặp | Đối chiếu | Điểm | Khoảng theo câu | Thắng/hòa/thua |','|:--|:--|--:|--:|--:|']
    def record(r,l):
        p=r['positive'];q=r['tie']
        return f"| {names[r['t']]} | {l} | {sign(r['delta'])} | [{sign(r['lo'])} đến {sign(r['hi'])}] | {p}/{q}/{4-p-q} |"
    for r in diff:rep.append(record(r,r['a']+' − '+r['b']))
    rep.extend(['','Một head cũ thất bại có thể do thay đổi hệ tọa độ hoặc độ lớn của h. Linear sau kém hơn linear trước cho biết thông tin khó khai thác hơn với bộ đọc và ngân sách này. Chưa thể kết luận thông tin biến mất. Mô hình sau có thêm 64 câu huấn luyện nên các cột trên không thay thế so sánh cùng ngân sách ở bảng chính.','',
       '## Dữ liệu đích ít có bù được bằng lịch sử không?','',
       'Kiểm tra phụ trên cùng 96 câu hoặc 56 ở CB. warm16 và head16 được dùng 16 nhãn đích với nguồn đã huấn luyện. zero dùng trực tiếp nguồn khi được cho tập nhãn đích. ind128 học LoRA mới trên 128 nhãn. Đây là các đối chiếu tại ngân sách cụ thể. Không suy ra hệ số giảm nhãn hay chọn mốc có lợi.','',
       '| Cặp | Đối chiếu | Điểm | Khoảng theo câu | Thắng/hòa/thua |','|:--|:--|--:|--:|--:|'])
    for r in early:rep.append(record(r,r['a']+' − '+r['b']))
    (P/'probe.md').write_text('\n'.join(rep)+'\n')
if __name__=='__main__':supplemental()
