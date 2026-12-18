// Symmetry-reduced THF resolvent. One warp sums the momentum orbits of a
// frequency. The analytic log derivatives give traces without eigenvectors.
template<typename T> struct Complex { T x,y; };
using Z = Complex<double>;

#define DEV __device__ __forceinline__
template<class T> DEV Complex<T> operator+(Complex<T> a,Complex<T> b) {return {a.x+b.x,a.y+b.y};}
template<class T> DEV Complex<T> operator-(Complex<T> a,Complex<T> b) {return {a.x-b.x,a.y-b.y};}
template<class T> DEV Complex<T> operator*(Complex<T> a,Complex<T> b) {return {a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x};}
template<class T> DEV Complex<T> operator*(T x,Complex<T> b) {return {x*b.x,x*b.y};}
template<typename T> DEV T sum32(T x) {
    #pragma unroll
    for (int j=16; j; j/=2) x+=__shfl_down_sync(0xffffffff,x,j);
    return x;
}
struct Orbit {double d2, gamma, c, cos3, weight;};
struct State {
    double mu, target, h3, hm, hf, hybrid, gc, m, tol;
    double prev_mu, prev_nu, done, nu, trials;
};

template<bool Final,typename Real=double>
DEV void evaluate(const Orbit* k, int nk, const double* w, const double* fdw,
                  int nw, const State* st, const Z* sig, double* out, const float4* diag=nullptr) {
    const int i=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x%32;
    if (i>=nw || (!Final && st->done) || st->done==2.) return;
    using V = Complex<Real>;
    const Real m=st->m;
    V a,e,f;
    if constexpr(sizeof(Real)==4){
        const float4 v=diag[i];
        a={v.x,float(st->gc)};
        e={v.y,float(st->gc)};
        f={v.z,v.w};
    } else {
        const double t=w[i]+st->mu;
        a={t-st->h3,st->gc};
        e={t-st->hm,st->gc};
        f={t-st->hf-sig[i].x,-sig[i].y};
    }
    const V l=e*e-V{m*m,0}, af=a*f;
    V ga={}, ge={}, gf={};
    Real mx=0, hybrid=0, trace=0;
    for(int j=lane; j<nk; j+=32) {
        const Orbit p=k[j];
        const Real d=p.d2, b=p.gamma+st->hybrid, c=p.c, y=2*b*c;
        const V x=af-V{b*b+c*c,0};
        const V r=x*x-V{y*y,0}, q=x*e+V{y*m*Real(p.cos3),0};
        const V df=d*f, u=x*l-df*e;
        // Eliminate the M and f doublets of the 6x6 valley Hamiltonian.
        // det = (x^2-y^2)(e^2-m^2) - 2 d f (x e + y m cos(3 phi)) + (d f)^2.
        // A,E,F are half its derivatives in a,e,f. Dividing by det gives
        // the three orbital averages by Jacobi's determinant identity.
        const V det=r*l-Real(2)*(df*q)+df*df;
        V inv;
        if constexpr(sizeof(Real)==4) {
            // Normalize first: |det|^2 can overflow even for finite float inputs.
            const float scale=1.f/fmaxf(fabsf(det.x),fabsf(det.y));
            const V z=scale*det;
            inv=((float(p.weight)*scale)/(z.x*z.x+z.y*z.y))*V{z.x,-z.y};
        } else {
            inv=(p.weight/(det.x*det.x+det.y*det.y))*V{det.x,-det.y};
        }
        const V A=f*u, E=e*r-df*x, F=a*u-d*q+d*df;
        if constexpr(Final) {
            ga=ga+A*inv;
            ge=ge+E*inv;
            gf=gf+F*inv;
            // The invariant off-diagonals follow from -d_m log(det)/2
            // and -d_b log(det)/4. Only their spectral densities are needed.
            mx+=((m*r+(y*Real(p.cos3))*df)*inv).y;
            hybrid+=((b*u+(c*y)*l+(c*m*Real(p.cos3))*df)*inv).y;
        } else {
            trace+=((A+E+F)*inv).y;
        }
    }
    if constexpr(Final) {
        Real v[8]={gf.x,gf.y,ga.x,ga.y,ge.x,ge.y,mx,hybrid};
        #pragma unroll
        for(int j=0;j<8;j++){
            Real z=sum32(v[j]);
            if(!lane) out[8*i+j]=z;
        }
    } else {
        double z=sum32(trace);
        if(!lane) out[i]=z*fdw[i];
    }
}

#define PARAMETERS const Orbit* k,int nk,const double* w,const double* fdw,int nw, \
                   const State* st,const Z* sig,double* out
extern "C" __global__ void filling(PARAMETERS) {
    evaluate<false>(k,nk,w,fdw,nw,st,sig,out);
}
extern "C" __global__ void observables(PARAMETERS) {
    evaluate<true>(k,nk,w,fdw,nw,st,sig,out);
}

// One 256-thread block. Only lane zero uses the result.
DEV double sum_filling(const double* partial,int n) {
    int tid=threadIdx.x;
    double value=0;
    for(int i=tid;i<n;i+=blockDim.x) value+=partial[i];
    __shared__ double tmp[8];
    value=sum32(value);
    if(tid%32==0) tmp[tid/32]=value;
    __syncthreads();
    if(tid<32) value=sum32(tid<8 ? tmp[tid] : 0.);
    return value;
}

// Same secant recurrence and stopping order as dmft_ipt.find_mu.
// A completed search skips all remaining nodes of the captured graph.
extern "C" __global__ void advance(State* s,const double* partial,int n,double tail,int step) {
    if(s->done) return;
    double value=sum_filling(partial,n);
    if(threadIdx.x==0){
        // Resident graphs may resume the search on their next launch.
        if(step<0) step=int(s->trials++);
        double nu=8.*(value+2.*tail)-12.;
        s->nu=nu;
        if((step!=1 && fabs(nu-s->target)<s->tol) || step==31) {
            s->done=1.;
            return;
        }
        double d=nu-s->prev_nu;
        double probe=2.;
#ifdef LOCAL_SECANT
        // A large first probe may skip a nearby crossing on a fine grid.
        if(fabs(nu-s->target)<.04) probe=.025;
#endif
        double delta=step==0 ? (nu<s->target ? probe : -probe) :
            (fabs(d)>1.e-9 ? (s->target-nu)*(s->mu-s->prev_mu)/d : 1.);
        s->prev_mu=s->mu;
        s->prev_nu=nu;
        s->mu+=fmax(-30.,fmin(30.,delta));
    }
}
