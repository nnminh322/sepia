from prepare import *
import itertools,xml.etree.ElementTree as ET
alias=dict(food='cuisine',staff='employees',place='location',service='customer care',menu='selection of dishes',ambience='atmosphere',price='cost')
seen=['Rate the sentiment about {x} and ignore {y}.','Ignore {y} and rate the sentiment about {x}.',
      'Judge {x} rather than {y}.','Set aside {y} and judge {x}.']
new=['Evaluate {x} instead of {y}.','Disregard {y} and evaluate {x}.',
     'The focus is {x} and not {y}.','Do not consider {y}. Give the rating for {x}.']
def build():
    rng=random.Random(204)
    rows=[];known=set()
    for s in ['train','test']:
        vals=list(enumerate(ET.parse(W/f'mams_{s}.xml').getroot()))
        rng.shuffle(vals)
        kept=0
        for i,e in vals:
            body=e.findtext('text')
            if norm(body) in known:continue
            gold={a.attrib['category']:a.attrib['polarity'] for a in e.iter('aspectCategory') if a.attrib['category'] in alias}
            eligible=[(x,y) for x,y in itertools.combinations(sorted(gold),2) if gold[x]!=gold[y]]
            if not eligible:continue
            a,b=rng.choice(eligible)
            bodyids=tok('Review: '+body)
            if len(bodyids)>112:continue
            known.add(norm(body))
            f=kept%4
            for view in (['seen','train_single'] if s=='train' else ['seen','new','repeat','alias','single','single_alias','reverse']):
                pair=[]
                for x,y in [(a,b),(b,a)]:
                    names=alias if view in ['alias','single_alias'] else {z:z for z in alias}
                    frame=f^1 if view=='reverse' else f
                    fmt='Rate the sentiment about {x}.' if view=='train_single' else 'Assess the sentiment towards {x}.' if view.startswith('single') else (seen if view=='seen' else new)[frame]
                    query=fmt.format(x=names[x],y=names[y])+' Respond with positive, neutral or negative.'
                    head=tok(query)
                    tail=bodyids*(4 if view=='repeat' else 1)+tok('Output:')+[1]
                    ids=head+tail
                    add(rows,x,s,i,view,body,T.decode(ids),ids,len(head),other=y,gold=gold[x],other_gold=gold[y],frame=frame,query=query)
                    pair.append(sorted(ids))
                if 'single' not in view:assert pair[0]==pair[1],(a,b,query,head)
            kept+=1
            if s=='train' and kept>=600:break
    dump('mams',rows)
    (H/'frames.json').write_text(json.dumps(dict(train=seen,test=new,alias=alias),indent=2))
if __name__=='__main__':build()
