from data import *
import torch,time
from transformers import AutoTokenizer,T5EncoderModel
from encode import check_model,DEVICE,batches

@torch.inference_mode()
def main():
    torch.set_num_threads(5)
    check_model()
    meta,tokens,te=build(AutoTokenizer.from_pretrained(C/'t5',local_files_only=True))
    save('queries.csv',meta)
    model=T5EncoderModel.from_pretrained(C/'t5',local_files_only=True).eval().to(DEVICE)
    # Features are cached locally, never mixed with text labels.
    cache={f'{view}{layer}':np.zeros((len(meta),1024),np.float32) for view in ('all','head','diff') for layer in (0,12,18,24)}
    done=0;start=time.time()
    for ii,ids,mask in batches(tokens,range(len(tokens)),limit=2560):
        sel=np.zeros((len(ii),3,ids.shape[1]),np.float32)
        for row,i in enumerate(ii):
            m=meta[i]
            sel[row,0,:len(tokens[i])]=1/len(tokens[i])
            sel[row,1,:m['hlen']]=1/m['hlen']
            for j in (0,1):
                a,b=m[f's{j}'],m[f'e{j}']
                if a>=0:sel[row,2,a:b]=(1-2*j)/(b-a)
        weights=torch.from_numpy(sel).to(DEVICE)
        result=model(input_ids=ids,attention_mask=mask,output_hidden_states=True)
        for layer in (0,12,18,24):
            z=(weights@result.hidden_states[layer]).cpu().numpy()
            for k,v in enumerate(('all','head','diff')):cache[v+str(layer)][ii]=z[:,k]
        done+=len(ii)
        if done%512<len(ii):print(DEVICE,done,round(time.time()-start,1),flush=True)
        del result
    for i in range(0,len(meta),2):
        if meta[i]['split']=='single':continue
        for key in ('all0','head0','diff0'):
            assert np.allclose(cache[key][i],cache[key][i+1],rtol=1e-4,atol=2e-5)
            # Mathematically identical token bags. Eliminate summation order artifacts.
            cache[key][i+1]=cache[key][i]
    assert done==len(meta) and all(np.isfinite(v).all() for v in cache.values())
    np.savez(D/'views.npz',**cache,tag=digest(H/'queries.csv'),source=digest(H/'data.py'))
    print('done',done,time.time()-start,flush=True)
if __name__=='__main__':main()
