// Four-vector regularized Anderson mixing on the GPU. Include after resident.cu.
constexpr int M=4;
struct Mixing {
    double gram[M][M], dx[M][5], dm[M][5], weight[M], alpha;
    int used, active;
};
static_assert(sizeof(Mixing)<=80*sizeof(double));
struct Pair {Z old, diff;};
static_assert(sizeof(Pair)==4*sizeof(double));
struct AndersonSettings {
    double density_scale, warmup, cutoff, growth, regularizer, max_weight;
    double base_alpha, min_alpha, sensitivity;
};
extern "C" __global__ void project(const Run* r, const Update* p, const Z* sig,
        const Z* next, int n, Pair* pairs, const double* filter, double* partial) {
    if(r->s.done!=1. || p->error) return;
    int i=blockIdx.x*32+threadIdx.x, pos=int(r->iter)%M;
    double prod[M]={};
    if(i<n){
        Z d=next[i]-sig[i];
        pairs[pos*n+i]={sig[i],d};
        #pragma unroll
        for(int k=0;k<M;k++){
            Z f=k==pos ? d : pairs[k*n+i].diff;
            prod[k]=(d.x*f.x+d.y*f.y)*filter[i];
        }
    }
    #pragma unroll
    for(int k=0;k<M;k++){
        double v=sum32(prod[k]);
        if(threadIdx.x==0) partial[k*gridDim.x+blockIdx.x]=v;
    }
}

// Solve (R^T R + lambda I) c = 1. Normalizing c imposes unit sum.
// Use one lane per matrix entry and shuffles for the elimination.
extern "C" __global__ void weights(const Run* r, const Update* p, Mixing* m,
        const double* partial, int tiles, const double* mixing,
        const AndersonSettings* cfg) {
    int t=threadIdx.x, it=int(r->iter), pos=it%M;
    if(r->s.done!=1. || p->error) {
        if(!t) m->active=0;
        return;
    }
    double dm[5]={p->a,p->e,p->nf,p->mx,p->af};
    if(t<5){
        m->dm[pos][t]=r->dm[t];
        m->dx[pos][t]=dm[t]-r->dm[t];
    }
    __syncwarp();
    #pragma unroll
    for(int k=0;k<M;k++) {
        double v=0.;
        for(int j=t;j<tiles;j+=32) v+=partial[k*tiles+j];
        if(t<5) v+=cfg->density_scale*cfg->density_scale*m->dx[pos][t]*m->dx[k][t];
        v=sum32(v);
        if(!t) m->gram[pos][k]=m->gram[k][pos]=v;
    }
    __syncwarp();
    // Near charge degeneracy the atomic probabilities respond strongly to mu.
    // Reduce extrapolation in proportion to the variance of the shell charge.
    double variance=fmax(0.,8.*(p->n_at+7.*p->nn_at-8.*p->n_at*p->n_at));
    double alpha=fmax(cfg->min_alpha,cfg->base_alpha/(1.+cfg->sensitivity*variance));
    int used=it ? m->used : 0;
    double norm=m->gram[pos][pos];
    bool reset=it<cfg->warmup || it>=cfg->cutoff || (used && norm>cfg->growth*m->gram[(pos+3)%4][(pos+3)%4]);
    used=reset ? 0 : min(used+1,M);
    int row=t/5, col=t%5;
    int a=(pos+M-row%M)%M,b=(pos+M-col%M)%M;
    double v=0.;
    if(row<used && col<used) v=m->gram[a][b]+(row==col?norm*cfg->regularizer+1.e-18:0.);
    else if(col==M && row<used) v=1.;
    else if(row==col) v=1.;
    #pragma unroll
    for(int k=0;k<M;k++){
        double diag=__shfl_sync(0xffffffff,v,k*6);
        double pivot=__shfl_sync(0xffffffff,v,k*5+col);
        double f=__shfl_sync(0xffffffff,v,min(row,3)*5+k);
        if(row==k) v/=diag;
        else v-=f*(pivot/diag);
    }
    double rhs=__shfl_sync(0xffffffff,v,min(t,3)*5+M);
    double c=t<used ? rhs : 0.;
    double total=sum32(c);
    double denom=__shfl_sync(0xffffffff,total,0);
    c/=used ? denom : 1.;
    bool invalid=__any_sync(0xffffffff,!isfinite(c) || fabs(c)>cfg->max_weight);
    if(t<M) m->weight[(pos+M-t)%M]=invalid || !used ? (t==0) : c;
    if(!t){
        m->active=1;
        m->used=invalid ? 0 : used;
        m->alpha=invalid || !used ? mixing[it] : alpha;
    }
}

extern "C" __global__ void mix_vectors(Run* r,const Mixing* m,const Pair* pairs,int n,Z* sig,const double* mixing) {
    if(!m->active || r->error) return;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    // The stopping test is evaluated on the last raw residual. Keep the
    // ordinary damped step on exit, including the density from commit().
    if(r->stop) {
        int it=int(r->iter)-1;
        if(i<n) {
            Pair p=pairs[it%M*n+i];
            sig[i]=p.old+mixing[it]*p.diff;
        }
        return;
    }
    if(i<n) {
        Z z={};
        #pragma unroll
        for(int k=0;k<M;k++) if(m->weight[k]!=0.) {
            Pair p=pairs[k*n+i];
            z=z+m->weight[k]*(p.old+m->alpha*p.diff);
        }
        sig[i]={z.x,fmin(z.y,-1.e-6)};
    }
    if(i==0) {
        for(int j=0;j<5;j++){
            double d=0.;
            for(int k=0;k<M;k++) if(m->weight[k]!=0.)
                d+=m->weight[k]*(m->dm[k][j]+m->alpha*m->dx[k][j]);
            r->dm[j]=d;
        }
        update_fields(r);
    }
}
