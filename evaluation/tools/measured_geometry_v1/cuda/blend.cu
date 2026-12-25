// The frozen renderer supplies the same visible ids, alphas, and center z as in the median audit.
#include "visibility.cuh"
#include <cub/device/device_segmented_radix_sort.cuh>

#define TRY(x) do { cudaError_t err=(x); if (err!=cudaSuccess) return (int)err; } while(0)

template<bool MS, bool store>
__global__ void layers(const int2* bounds, const int* ids, const float2* xy, const float4* q,
                      const float* z, const double* shape, const double* k, int w,int step,
                      int firstrow,int npix, int* ends, float* center,float* peak,float* mass,
                      float4* check,int size) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=npix)return;
    const int width=(w+step-1)/step;
    int x=(i%width)*step,y=(i/width+firstrow)*step;
    int2 range=bounds[(y/16)*((w+15)/16)+x/16];
    Pixel p={ids,xy,q,z,range.x,range.y,x+(MS?.5f:0.f),y+(MS?.5f:0.f)};
    float T=1.f;
    int start=(store && i)?ends[i-1]:0,n=0;
    double total=0.,m1=0.,fallback=0.,reorder=0.;
    if(store){
       double dx=(x-k[2])/k[0],dy=(y-k[3])/k[1];

       for(int j=range.x;j<range.y;j++){
          int g=ids[j];float wt=p.contribution<MS>(g,T);
          if(wt<0)break;
          if(!wt)continue;
          const double* a=shape+20LL*g;
          double u=a[0]*dx+a[1]*dy+a[2],v=a[4]*dx+a[5]*dy+a[6],b=a[8]*dx+a[9]*dy+a[10];
          double r=(u*a[3]+v*a[7]+b*a[11])/(u*u+v*v+b*b);
          double sd=a[12]/sqrt(u*u+v*v+b*b);
          if(!(sd>0.) || !isfinite(sd) || !(r>0.) || !isfinite(r) || !isfinite((float)r) || !((float)r>0.f)){
             r=z[g];fallback+=wt;sd=a[17];
          }
          double linear=z[g]+a[15]*(x-a[13])+a[16]*(y-a[14]);
          double ld=a[18];
          if(!(linear>0.)||!isfinite(linear)||!isfinite((float)linear)||!((float)linear>0.f)||!(ld>0.)||!isfinite(ld)){
             linear=z[g];ld=a[17];reorder+=wt;
          }
          int o=start+n++;
          center[o]=z[g];peak[o]=(float)r;mass[o]=wt;
          center[5LL*size+o]=linear;
          center[6LL*size+o]=a[17];
          center[7LL*size+o]=sd;
          center[8LL*size+o]=ld;
          total+=wt;m1+=double(wt)*z[g];
       }
       if(start+n!=ends[i])total=NAN;
       check[i]=make_float4(total,m1,fallback,reorder);
    }else{
       for(int j=range.x;j<range.y;j++){
           float wt=p.contribution<MS>(ids[j],T);
           if(wt<0)break;
           if(wt>0)++n;
       }
       ends[i]=n;
    }
}
__device__ inline double beta(double t){return t*t*(3.-2.*t);}
__device__ inline double portion(double a,double b,double p){
    return fmax(0.,fmin(b,1.-p)-fmax(a,p))/(1.-2.*p);
}
__global__ void aggregate(int n,const int* ends,const float* sorted,const float* weight,float* out,int offset) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int start=i?ends[i-1]:0,end=ends[i];
    double total=0.;
    for(int j=start;j<end;++j)total+=weight[j];
    double t=0.,mean=0.,trim10=0.,trim20=0.,smooth=0.,median=0.;
    for(int j=start;j<end;++j){
        double w=weight[j],d=sorted[j],l=t/total;
        t+=w;
        double r=t/total;
        mean+=w*d;
        if(median==0. && t>=total*.5)median=d;
        trim10+=d*portion(l,r,.1);
        trim20+=d*portion(l,r,.2);
        smooth+=d*(beta(r)-beta(l));
    }
    float* dst=out+10*i+offset;
    if(offset==0){dst[0]=total?mean/total:0.;dst[1]=median;}
    else if(offset==2){dst[0]=median;dst[1]=total?mean/total:0.;}
    else {dst[0]=total?mean/total:0.;dst[1]=median;dst[2]=trim20;}
}

__global__ void mixture(int n, const int* ends,const float* scratch,int size,float* out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int start=i?ends[i-1]:0,end=ends[i];
    if(start==end)return;
    double total=0.;
    for(int j=start;j<end;j++)total+=scratch[2LL*size+j];
    for(int t=0;t<3;++t){
        const float* mean=scratch+(t==2?5LL:t)*size;
        const float* sigma=scratch+(6LL+t)*size;
        double lo=mean[start],hi=lo;
        for(int j=start;j<end;++j){
            lo=fmin(lo,double(mean[j]));hi=fmax(hi,double(mean[j]));
            if(!isfinite(sigma[j]) || sigma[j]<0){lo=NAN;hi=NAN;break;}
        }
        // CDF at the median is 1/2. Using erf avoids a separate normalising step.
        for(int iter=0;iter<56 && float(hi)!=float(lo);iter++){
            double mid=(lo+hi)*.5,v=0.;
            for(int j=start;j<end;++j){
                double a=mid-mean[j];
                double u=(sigma[j]>0)?a*(.7071067811865475244/sigma[j]):(a>=0.?10.:-10.);
                double f=fabs(u)>6.0?copysign(1.,u):erf(u);
                v+=scratch[2LL*size+j]*f;
            }
            if(v>=0.)hi=mid;else lo=mid;
        }
        out[10*i+7+t]=float(.5*(lo+hi));
    }
}
extern "C" int raygrid(const int2* bounds,const int* ids,const float2* xy,const float4* q,
        const float* z,const double* shape,const double* k,int width,int stride,int firstrow,int count,
        int* ends,float* scratch,float4* check,float* out,int ms,int size,void* temp,size_t* bytes) {
    int blocks=(count+255)/256;
    if(!scratch) {
       if(ms)layers<true,false><<<blocks,256>>>(bounds,ids,xy,q,z,shape,k,width,stride,firstrow,count,ends,nullptr,nullptr,nullptr,nullptr,0);
       else layers<false,false><<<blocks,256>>>(bounds,ids,xy,q,z,shape,k,width,stride,firstrow,count,ends,nullptr,nullptr,nullptr,nullptr,0);
       TRY(cudaGetLastError());return 0;
    }
    float* center=scratch,*peak=scratch+size,*mass=scratch+2LL*size;
    float* sorted=scratch+3LL*size,*wt=scratch+4LL*size;
    if(!temp){
        TRY(cub::DeviceSegmentedRadixSort::SortPairs(nullptr,*bytes,center,sorted,mass,wt,size,count,ends-1,ends));
        return 0;
    }
    if(ms)layers<true,true><<<blocks,256>>>(bounds,ids,xy,q,z,shape,k,width,stride,firstrow,count,ends,center,peak,mass,check,size);
    else layers<false,true><<<blocks,256>>>(bounds,ids,xy,q,z,shape,k,width,stride,firstrow,count,ends,center,peak,mass,check,size);
    TRY(cudaGetLastError());
    mixture<<<blocks,256>>>(count,ends,scratch,size,out);
    TRY(cudaGetLastError());
    for(int j=0;j<3;j++){
        size_t sz=*bytes;
        float* input=j==0?center:(j==1?peak:center+5LL*size);
        TRY(cub::DeviceSegmentedRadixSort::SortPairs(temp,sz,input,sorted,mass,wt,size,count,ends-1,ends));
        aggregate<<<blocks,256>>>(count,ends,sorted,wt,out,2*j);
        TRY(cudaGetLastError());
    }
    return 0;
}
