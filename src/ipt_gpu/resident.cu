// Symmetric-phase iteration, after external/tbg-ipt/src/{dmft_ipt,ipt}.py.
// MIT, Copyright (c) 2026 Andrey Ustyuzhanin and the tbg-ipt contributors.
// Appended to symmetric.cu and weiss.cu before NVRTC compilation.
struct Run {
    State s;                             // 0..13
    double iter, stop, error;            // 14..16
    double maxit, tol_sig, tol_dm, eta;  // 17..20
    double beta, u, v, w1, w3, j, u2, tail; // 21..28
    double dm[5], lmf;                        // 29..33 (a,e,f,mx,af)
};
// The final search and all reported observables always use full precision.
// Only the intermediate lattice evaluations can opt into mixed precision.
#define MIXED_ARGS const Orbit* k,int nk,const double* w,const double* fdw,int nw, \
                   const Run* run,const Z* sig,double* out
extern "C" __global__ void prepare_diag(const Run* run,const double* w,const Z* sig,
                                        int n,float4* diag) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n || run->stop || run->s.done) return;
    const State& s=run->s;
    const double t=w[i]+s.mu;
    diag[i]={float(t-s.h3),float(t-s.hm),float(t-s.hf-sig[i].x),-float(sig[i].y)};
}
extern "C" __global__ void trial_float(MIXED_ARGS, const float4* diag) {
    if(!run->stop) evaluate<false,float>(k,nk,w,fdw,nw,&run->s,sig,out,diag);
}
extern "C" __global__ void step_float(MIXED_ARGS, const float4* diag) {
    if(!run->stop && run->s.done==1.) evaluate<true,float>(k,nk,w,fdw,nw,&run->s,sig,out,diag);
}
extern "C" __global__ void begin_final(Run* run) {
    run->s.done=0.;
    run->s.trials=0.;
}
struct Update {
    double nf, mut, n0, error;            // weiss.cu ABI
    double a, e, mx, af, corr;
    double n_at, nn_at, holes, weights[8];
};
DEV Z inverseZ(Z z) {
    return (1./(z.x*z.x+z.y*z.y))*Z{z.x,-z.y};
}
DEV double norm2Z(Z z) { return z.x*z.x+z.y*z.y; }

extern "C" __global__ void make_base(const Run* r, const double* vals, const Z* sig,
                                     int nw, Z* base) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=nw || r->s.done!=1.) return;
    Z g={vals[8*i], vals[8*i+1]};
    base[i]=inverseZ(g)+Z{7*r->u*(r->dm[2]-.5)-r->s.mu,0.}+sig[i];
}

// One block per invariant component. Component 5 is the correction in <nn>.
extern "C" __global__ void reduce_dm(const double* vals, const double* fdw,
                                     const double* occupied, const Z* sig, int nw,
                                     const Run* r, Update* p) {
    int j=blockIdx.x, t=threadIdx.x;
    if(r->s.done!=1.) {
        if(!j && !t) p->nf=__longlong_as_double(0x7ff8000000000000LL);
        return;
    }
    double v=0;
    int col=j==0?1:j==1?3:j==2?5:j==3?6:7;
    for(int i=t;i<nw;i+=blockDim.x) {
        const double* g=vals+8*i;
        v+=j==5 ? (sig[i].x*g[1]+sig[i].y*g[0])*occupied[i] : g[col]*fdw[i];
    }
    __shared__ double tmp[8];
    v=sum32(v);
    if(t%32==0) tmp[t/32]=v;
    __syncthreads();
    if(t<32) {
        v=sum32(t<8?tmp[t]:0.);
        if(!t) {
            if(j==0) p->nf=v;
            if(j==1) p->a=v+r->tail;
            if(j==2) p->e=v+r->tail;
            if(j==3) p->mx=v;
            if(j==4) p->af=v;
            if(j==5) p->corr=v/(3.141592653589793*7*r->u);
        }
    }
}
DEV double max32(double x) {
    #pragma unroll
    for(int i=16;i;i/=2) x=fmax(x,__shfl_down_sync(0xffffffff,x,i));
    return x;
}
extern "C" __global__ void atomic_model(const Run* r, Update* p, const double* log_binom) {
    if(r->s.done!=1.) return;
    int m=threadIdx.x;
    double x=m-4.;
    double lw=m<=8 ? log_binom[m]-r->beta*(.5*r->u*x*x-r->s.mu*x) : -1.e300;
    double maximum=max32(lw);
    maximum=__shfl_sync(0xffffffff,maximum,0);
    double prob=m<=8 ? exp(lw-maximum) : 0.;
    double total=sum32(prob);
    prob/=__shfl_sync(0xffffffff,total,0);
    double next=__shfl_down_sync(0xffffffff,prob,1);
    if(m<8) p->weights[m]=((8-m)*prob+(m+1)*next)/8.;
    double n=sum32(m*prob), nn=sum32(m*m*prob), holes=sum32((8-m)*prob);
    if(!m) {
        p->n_at=n/8.;
        p->nn_at=(nn-n)/56.;
        p->holes=holes/8.;
    }
}

DEV double coeff(const Update* p) {
    return (p->nf+6*(p->nf*p->nf-p->corr)-7*p->nf*p->nf)/(p->n0*(1-p->n0));
}
extern "C" __global__ void interpolate(const Run* r,const Update* p, const double* w,
    const double* re,const double* im,int nw,Z* sig,const double* mixing,double* residuals) {
    if(r->stop || r->s.done!=1. || p->error) return;
    int i=blockIdx.x*blockDim.x+threadIdx.x, t=threadIdx.x;
    double delta=0., mag=0.;
    if(i<nw) {
        double mu=r->s.mu, u=r->u, eta=r->eta, var=p->n0*(1-p->n0);
        Z ratio;
        if(fmin(p->n_at,p->holes)<1.e-9) {
            double pole=u*(p->holes<p->n_at ? 2.5 : -2.5)-mu;
            ratio=(1./(7*u*u*var))*Z{w[i]-pole,eta};
        } else {
            Z ga={};
            #pragma unroll
            for(int m=0;m<8;m++) {
                double pole=u*(m-3.5)-mu;
                ga=ga+p->weights[m]*inverseZ({w[i]-pole,eta});
            }
            Z sat=Z{w[i]+mu-7*u*(p->n_at-.5), eta}-inverseZ(ga);
            ratio=((p->n_at+6*p->nn_at-7*p->n_at*p->n_at)/var)*inverseZ(sat);
        }
        Z b=(1./(7*u*u*var))*Z{w[i]+p->mut,eta}-ratio;
        Z s2={re[nw-1+i],im[nw-1+i]};
        Z z=coeff(p)*s2*inverseZ(Z{1.,0.}-b*s2);
        if(z.y>-1.e-6) z.y=-1.e-6;
        double alpha=mixing[int(r->iter)];
        delta=norm2Z(z-sig[i]);
        mag=norm2Z(z);
        if(!isfinite(delta) || !isfinite(mag)) delta=1.e300;
        sig[i]=alpha*z+(1-alpha)*sig[i];
    }
    delta=max32(delta);
    mag=max32(mag);
    if(!(t%32)){
        int j=(i/32)*2;
        residuals[j]=delta;
        residuals[j+1]=mag;
    }
}

DEV void update_fields(Run* r) {
    double na=8*r->dm[0]-4, ne=8*r->dm[1]-4, nf=8*r->dm[2]-4;
    r->s.h3=r->w1*nf+r->v*(na+ne);
    r->s.hm=r->w3*nf+r->v*(na+ne)-r->j*(r->dm[2]-.5);
    r->s.hf=-3.5*r->u+r->w1*na+r->w3*ne-r->j*(r->dm[1]-.5)+6*r->u2*nf+7*r->u*r->dm[2];
    r->s.hybrid=r->lmf ? 0. : -r->w1*r->dm[4];
}

// Advance only once the secant search has finished. A final search on the
// mixed state produces observables without consuming an extra random alpha.
extern "C" __global__ void commit(Run* r,const Update* p,const double* mixing,
                                   const double* residuals,int nwarps,double* history) {
    if(r->s.done!=1.) return;
    if(p->error) {
        if(!threadIdx.x) {
            r->error=p->error;
            r->s.done=2.;
        }
        return;
    }
    int lane=threadIdx.x;
    double delta=0., mag=0.;
    for(int j=lane;j<nwarps;j+=32) {
        delta=fmax(delta,residuals[2*j]);
        mag=fmax(mag,residuals[2*j+1]);
    }
    delta=max32(delta);
    mag=max32(mag);
    if(lane) return;
    if(delta>=1.e300 || !isfinite(p->nf)) {
        r->error=3.; r->s.done=2.; return;
    }
    double ds=sqrt(delta)/fmax(sqrt(mag),1.e-9);
    int it=int(r->iter);
    double alpha=mixing[it], dd=0.;
    double dm[5]={p->a,p->e,p->nf,p->mx,p->af};
    #pragma unroll
    for(int j=0;j<5;j++) {
        dd=fmax(dd,fabs(dm[j]-r->dm[j]));
        r->dm[j]=alpha*dm[j]+(1.-alpha)*r->dm[j];
    }
    double* h=history+10*it;
    h[0]=++r->iter; h[1]=r->s.mu; h[2]=p->mut; h[3]=p->nf; h[4]=p->n0;
    h[5]=p->nf*p->nf-p->corr; h[6]=coeff(p); h[7]=ds; h[8]=dd;
    h[9]=8*(p->a+p->e+p->nf)-12;
    r->stop=(r->iter>=r->maxit || (r->iter>3 && ds<r->tol_sig && dd<r->tol_dm));
    update_fields(r);
    r->s.done=r->stop ? 2. : 0.; r->s.trials=0.;
}
