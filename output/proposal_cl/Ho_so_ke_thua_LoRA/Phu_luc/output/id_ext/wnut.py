from prepare import *
names={'corporation':'company','group':'group','location':'location','creative-work':'creative work','person':'person','product':'product'}
alias={'corporation':'business','group':'team','location':'place','creative-work':'artistic creation','person':'individual','product':'item'}
seen=['Look for a {x} and skip the {y} category.','Skip the {y} category and look for a {x}.',
      'Check for a {x} instead of a {y}.','Ignore the {y} label and check for a {x}.']
new=['Is there a {x} in this message? Disregard the category {y}.',
     'Disregard the category {y}. Is there a {x} in this message?',
     'Detect mentions of a {x} but exclude the class {y}.',
     'Exclude the class {y} but detect mentions of a {x}.']
def build():
    rows=[];known=set();rng=random.Random(842)
    for s,file in [('train','wnut17train.conll'),('test','emerging.test.annotated')]:
        vals=list(enumerate((W/file).read_text().replace('\n\t\n','\n\n').strip().split('\n\n')))
        assert len(vals)==dict(train=3394,test=1287)[s],len(vals)
        rng.shuffle(vals);kept=0
        for i,segment in vals:
            q=[r.split('\t') for r in segment.splitlines() if r.strip()]
            text=' '.join(w for w,v in q)
            present=sorted(set(v[2:] for w,v in q if v!='O'))
            absent=sorted(set(names)-set(present))
            if not present or not absent or norm(text) in known:continue
            body=tok('Message: '+text)
            if len(body)>112:continue
            known.add(norm(text));a,b=rng.choice(present),rng.choice(absent)
            f=kept%4
            for view in (['seen','train_single'] if s=='train' else ['seen','new','repeat','alias','single','single_alias','reverse']):
                pair=[]
                for x,y in ((a,b),(b,a)):
                    frame=f^1 if view=='reverse' else f
                    vocab=alias if view in ('alias','single_alias') else names
                    fmt='Look for a {x}.' if view=='train_single' else 'Does this message mention a {x}?' if view.startswith('single') else (seen if view=='seen' else new)[frame]
                    query=fmt.format(x=vocab[x],y=vocab[y])+' Answer yes or no.'
                    head=tok(query);ids=head+body*(4 if view=='repeat' else 1)+tok('Output:')+[1]
                    add(rows,x,s,i,view,text,T.decode(ids),ids,len(head),other=y,gold='yes' if x==a else 'no',other_gold='no' if x==a else 'yes',frame=frame,query=query)
                    pair.append(sorted(ids))
                if 'single' not in view:assert pair[0]==pair[1]
            kept+=1
            if kept==dict(train=600,test=300)[s]:break
    dump('wnut',rows)
    (H/'wnut_frames.json').write_text(json.dumps(dict(train=seen,test=new,names=names,alias=alias),indent=2))
if __name__=='__main__':build()
