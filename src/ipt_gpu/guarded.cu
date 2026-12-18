// Appended to resident.cu only for the guarded FP64 solver.
// Save the last trial on each side across graph replays. Before bracketing,
// slot 0 is the expected direction of increasing accuracy, slot 1 the opposite.
struct MuBracket {
    double x[2], f[2], refinements;
};

extern "C" __global__ void guarded_advance(Run* r,const double* partial,int n,
                                            double tail,MuBracket* b,int limit) {
    State* s=&r->s;
    if(s->done) return;
    double value=sum_filling(partial,n);
    if(threadIdx.x) return;
    int step=int(s->trials++);
    s->nu=8.*(value+2.*tail)-12.;
    double f=s->nu-s->target;
    if(fabs(f)<s->tol) {
        s->done=1.;
        return;
    }
    // Never commit an unconverged filling. The caller can retry the solve.
    if(!isfinite(f) || step+1>=limit) {
        r->error=4.;
        s->done=2.;
        return;
    }
    if(step==0) {
        s->prev_mu=s->mu;
        s->prev_nu=s->nu;
        b->x[0]=b->x[1]=s->mu;
        b->f[0]=b->f[1]=f;
        b->refinements=0.;
    } else if(b->refinements==0.) {
        int side=(step-1)%2;
        if((f<0.)!=(b->f[side]<0.)) {
            // Consecutive probes on this side straddle a root.
            b->x[1-side]=s->mu;
            b->f[1-side]=f;
        } else {
            b->x[side]=s->mu;
            b->f[side]=f;
        }
    } else {
        int side=(f<0.)==(b->f[0]<0.) ? 0 : 1;
        b->x[side]=s->mu;
        b->f[side]=f;
    }
    if((b->f[0]<0.)==(b->f[1]<0.)) {
        // Probe both directions from the last chemical potential, starting
        // at 0.025 meV. Stop after 16 radii (819.2 meV on each side).
        if(step>=32) {
            r->error=4.;
            s->done=2.;
            return;
        }
        double radius=.025*(1<<(step/2));
        double sign=s->prev_nu<s->target ? 1. : -1.;
        s->mu=s->prev_mu+(step%2 ? -sign : sign)*radius;
        return;
    }
    // Interpolate inside the bracket, forcing bisection at least every
    // second refinement and on every refinement after the first eight.
    int k=int(b->refinements++);
    double t=(k<8 && k%2==0) ? b->f[0]/(b->f[0]-b->f[1]) : .5;
    if(!(t>0. && t<1.)) t=.5;
    s->mu=b->x[0]+t*(b->x[1]-b->x[0]);
}
