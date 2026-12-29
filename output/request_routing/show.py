from data import *
def read(name):return list(csv.DictReader((H/name).open()))
s=read('summary.csv');f=read('frames.csv');g=read('geometry.csv')
if __name__=='__main__':
 for a in dict.fromkeys(r['method'] for r in s):
    print('%21s'%a,*['%5.1f/%5.1f/%5.1f'%tuple(float(r[k]) for k in ['route','pair','em']) for r in s if r['method']==a])
 print('frames')
 for split in ('new','alias'):
    for a in ('all24_sig','all24_maha','head24_maha','diff24_linear','diff24_own','diff24_aux','diff24_aux_swap','diff18_aux_swap'):
        print(split,a,*['%4.1f'%float(r['route']) for r in f if r['method']==a and r['split']==split])
    for a in ('all24','head24','diff24','diff18'):
        print(split,a,'cos',*['%.2f'%float(r['cos_train']) for r in g if r['view']==a and r['split']==split])
