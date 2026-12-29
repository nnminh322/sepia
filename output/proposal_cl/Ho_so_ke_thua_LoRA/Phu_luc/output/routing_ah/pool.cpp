// Packed masked softmax attention for CPU. No padding, no inter-example state.
#include <algorithm>
#include <cmath>
#include <cstdint>
constexpr int D=1024;
using half_t=__fp16;
inline float dot(const float* __restrict a,const float* __restrict b) {
    float x=0;
    for(int k=0;k<D;k++) x+=a[k]*b[k];
    return x;
}
inline void add(float* __restrict a,const float* __restrict b,float v) {
    for(int k=0;k<D;k++) a[k]+=v*b[k];
}
extern "C" void pool(const half_t* data,const int64_t* pos,const int64_t* len,int n,
                     const float* w,int q,float* out,const float* upstream,float* grad) {
    alignas(64) float x[128*D],a[128];
    for(int i=0;i<n;i++){
        int L=len[i];
        const half_t* p=data+pos[i]*D;
        for(int j=0;j<L*D;j++)x[j]=p[j];
        for(int h=0;h<q;h++){
            float* y=out+(i*q+h)*D;
            float mx=-1e30f;
            for(int t=0;t<L;t++){a[t]=dot(x+t*D,w+h*D);mx=std::max(mx,a[t]);}
            float den=0;
            for(int t=0;t<L;t++){a[t]=std::exp(a[t]-mx);den+=a[t];}
            if(upstream){
                const float *g=upstream+(i*q+h)*D;
                float mu=dot(g,y);
                for(int t=0;t<L;t++)add(grad+h*D,x+t*D,(dot(g,x+t*D)-mu)*a[t]/den);
            }else{
                std::fill(y,y+D,0.f);
                for(int t=0;t<L;t++)add(y,x+t*D,a[t]/den);
            }
        }
    }
}
