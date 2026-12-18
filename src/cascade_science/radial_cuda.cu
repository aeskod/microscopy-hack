// Angular integration of all five invariant THF Green functions, FP64.
// Input layout per radius: weight, tan(delta), 4 moments, b, p, d, cos(3phi).
// Angular mode integrates arcs. Node mode provides a discrete control.
using Z = double2;
#define INL __device__ __forceinline__
INL Z operator+(Z a, Z b) {return {a.x+b.x, a.y+b.y};}
INL Z operator-(Z a, Z b) {return {a.x-b.x, a.y-b.y};}
INL Z operator*(Z a, Z b) {return {a.x*b.x-a.y*b.y, a.x*b.y+a.y*b.x};}
INL Z operator*(double a, Z b) {return {a*b.x,a*b.y};}
INL Z operator-(Z a, double b) {return {a.x-b,a.y};}
INL double norm2(Z a) {return a.x*a.x+a.y*a.y;}
INL Z reciprocal(Z a) {
    const double scale=1./norm2(a);
    return {a.x*scale,-a.y*scale};
}
INL Z root(Z a) {
    const double v=sqrt(.5*(hypot(a.x,a.y)+fabs(a.x)));
    if (v==0.) return {0.,0.};
    if (a.x>=0.) return {v,a.y/(2.*v)};
    return {fabs(a.y)/(2.*v),copysign(v,a.y)};
}
INL Z angle(Z v, double t) {
    // (2/pi)*arctan(v/t), Re(v)>0, t>=0. Avoid subtracting two large logs.
    if (t==0.) return {1.,0.};
    constexpr double inv_pi=.318309886183790671537767526745028724;
    const double u=fabs(v.y), d=t-u;
    const double l=log1p(4.*t*u/(v.x*v.x+d*d));
    return {inv_pi*atan2(2.*t*v.x,t*t-norm2(v)),.5*inv_pi*copysign(l,v.y)};
}
INL double total(double x) {
    #pragma unroll
    for (int d=16;d;d/=2) x+=__shfl_down_sync(0xffffffff,x,d);
    return x;
}
INL void output(Z* out, int lane, Z a) {
    double x=total(a.x), y=total(a.y);
    if (lane==0) *out={x,y};
}

extern "C" __global__ void sectors(const double* rule, int n, int angular, double m,
                                    const Z* fvec, const Z* cvec, int size, Z* out) {
    const int i=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x%32;
    if (i>=size) return;
    const Z f=fvec[i], e=cvec[i], l=e*e-m*m;
    Z gf={}, ga={}, ge={}, gm={}, gb={};
    for (int k=lane;k<n;k+=32) {
        const double w=rule[k], b=rule[6*n+k], p=rule[7*n+k], d=rule[8*n+k];
        const double y=2.*b*p;
        const Z x=e*f-(b*b+p*p), df=d*f, r=x*x-y*y;
        const Z h=r*l-2.*(df*x*e)+df*df, j=(-2.*m*y)*df;
        const Z u=x*l-df*e;
        Z J, K;
        if (angular) {
            const double a0=rule[2*n+k];
            const Z ih=reciprocal(h), ratio=j*ih, z=ratio*ratio;
            // J and K integrate 1/D and cos(3phi)/D over the same clipped arc.
            if (norm2(z)<1.e-8) {
                const Z poly=Z{rule[3*n+k],0.}+z*(Z{rule[4*n+k],0.}+rule[5*n+k]*z);
                J=ih*(Z{a0,0.}+z*poly);
                K=(-1.)*(ratio*ih*poly);
            } else {
                const Z v=root(Z{1.,0.}-z);
                const Z fac=angle(v,rule[n+k])*reciprocal(v);
                J=ih*fac;
                K=(Z{a0,0.}-fac)*reciprocal(j);
            }
        } else {
            const double q=rule[9*n+k];
            J=reciprocal(h+q*j);
            K=q*J;
        }
        J=w*J;
        K=w*K;
        gf=gf+(e*u-d*(x*e)+d*df)*J-(d*m*y)*K;
        ga=ga+(f*u)*J;
        ge=ge+(e*r-df*x)*J;
        gm=gm+(m*r)*J+y*(df*K);
        gb=gb+(b*u+(p*y)*l)*J+(p*m)*(df*K);
    }
    output(out+5*i, lane, gf);
    output(out+5*i+1, lane, ga);
    output(out+5*i+2, lane, ge);
    output(out+5*i+3, lane, gm);
    output(out+5*i+4, lane, gb);
}
