// THF Schur complement, following external/tbg-ipt/src/ksum_nb.py (MIT,
// Copyright (c) 2026 Andrey Ustyuzhanin and the tbg-ipt contributors).
// Each warp integrates 32 frequencies for one k. No atomic accumulation.
struct Z { double x, y; };
#define INLINE __device__ __forceinline__
INLINE Z operator+(Z a, Z b) { return {a.x+b.x, a.y+b.y}; }
INLINE Z operator-(Z a, Z b) { return {a.x-b.x, a.y-b.y}; }
INLINE Z operator*(Z a, Z b) { return {a.x*b.x-a.y*b.y, a.x*b.y+a.y*b.x}; }
INLINE Z operator*(double a, Z b) { return {a*b.x, a*b.y}; }
INLINE Z conjz(Z a) { return {a.x, -a.y}; }
INLINE Z recip(Z a) { return (1.0/(a.x*a.x+a.y*a.y))*conjz(a); }

template<int F>
INLINE void invert(Z (&s)[F][F]) {
    if constexpr (F == 2) {
        Z t = recip(s[0][0]*s[1][1] - s[0][1]*s[1][0]);
        Z a = s[0][0];
        s[0][0] = t*s[1][1];
        s[1][1] = t*a;
        s[0][1] = (-1.0*t)*s[0][1];
        s[1][0] = (-1.0*t)*s[1][0];
    } else {
        // In-place Gauss-Jordan for the general, valley-mixing case.
        // The retarded broadening gives the Schur block positive imaginary part.
        #pragma unroll
        for (int p=0; p<F; ++p) {
            Z inv = recip(s[p][p]);
            s[p][p] = {1., 0.};
            #pragma unroll
            for (int j=0; j<F; ++j) s[p][j] = inv*s[p][j];
            #pragma unroll
            for (int i=0; i<F; ++i) if (i != p) {
                Z a = s[i][p];
                s[i][p] = {};
                #pragma unroll
                for (int j=0; j<F; ++j) s[i][j] = s[i][j] - a*s[p][j];
            }
        }
    }
}

INLINE void integrate(Z* dst, Z value, double weight) {
    Z z = weight*value;
    #pragma unroll
    for (int i=16; i>0; i/=2) {
        z.x += __shfl_down_sync(0xffffffff, z.x, i);
        z.y += __shfl_down_sync(0xffffffff, z.y, i);
    }
    if (threadIdx.x % 32 == 0) *dst = z;
}

// h contains diag(eps), W, V and Hff. u rotates the conduction block back.
// D=6 for a decoupled valley, D=12 for the full Hamiltonian.
template<int F, bool Full>
__global__ void green(const Z* h, const Z* u, const double* w, const Z* sig,
                      const double* fdw, double mu, double gc, int nw,
                      Z* partial, Z* spectra) {
    constexpr int C=2*F, D=C+F;
    int k = blockIdx.y, t = blockIdx.x*blockDim.x + threadIdx.x;
    if ((t/32)*32 >= nw) return;  // only entire warps can exit before shuffles
    int f = t < nw ? t : 0;
    double x = w[f]+mu, weight = t < nw ? fdw[t] : 0.;
    h += k*D*D;
    u += k*C*C;
    partial += (k*((nw+31)/32) + t/32)*D*D;
    spectra += k*D*nw;
    Z g[C], s[F][F];
    #pragma unroll
    for (int a=0; a<C; ++a) g[a] = recip({x-h[a*D+a].x, gc});
    #pragma unroll
    for (int i=0; i<F; ++i) {
        #pragma unroll
        for (int j=0; j<F; ++j) {
            Z z = i==j ? Z{x,0.}-sig[f] : Z{};
            z = z - h[(C+i)*D+C+j];
            #pragma unroll
            for (int a=0; a<C; ++a)
                z = z - (h[(C+i)*D+a]*h[a*D+C+j])*g[a];
            s[i][j] = z;
        }
    }
    invert(s);
    #pragma unroll
    for (int i=0; i<F; ++i) {
        if (t < nw) spectra[(C+i)*nw+t] = s[i][i];
        #pragma unroll
        for (int j=0; j<F; ++j)
            integrate(partial+(C+i)*D+C+j, s[i][j], weight);
    }
    Z diagonal[C] = {};
    #pragma unroll
    for (int a=0; a<C; ++a) {
        Z cf[F] = {};
        #pragma unroll
        for (int i=0; i<F; ++i) {
            Z fc = {};
            #pragma unroll
            for (int j=0; j<F; ++j) {
                cf[i] = cf[i] + h[a*D+C+j]*s[j][i];
                fc = fc + s[i][j]*h[(C+j)*D+a];
            }
            cf[i] = cf[i]*g[a];
            integrate(partial+a*D+C+i, cf[i], weight);
            integrate(partial+(C+i)*D+a, fc*g[a], weight);
        }
        #pragma unroll
        for (int b=0; b<C; ++b) {
            Z z = {};
            #pragma unroll
            for (int j=0; j<F; ++j) z = z + cf[j]*h[(C+j)*D+b];
            z = z*g[b];
            if (a == b) z = z + g[a];
            integrate(partial+a*D+b, z, weight);
            if constexpr (Full) {
                #pragma unroll
                for (int i=0; i<C; ++i)
                    diagonal[i] = diagonal[i] + u[i*C+a]*conjz(u[i*C+b])*z;
            }
        }
    }
    if constexpr (Full) {
        if (t < nw) {
            #pragma unroll
            for (int i=0; i<C; ++i) spectra[i*nw+t] = diagonal[i];
        }
    }
}

extern "C" __global__ void integrate_k(const Z* spectra, const double* wk, int nk,
                                        int stride, int skip, Z* out) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= stride) return;
    if (skip && i % (3*skip/2) < skip) { out[i] = {}; return; }
    Z sum = {};
    for (int k=0; k<nk; ++k) sum = sum + wk[k]*spectra[k*stride+i];
    out[i] = sum;
}

extern "C" __global__ void integrate_w(const Z* partial, int nk, int size, int warps, Z* out) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= nk*size) return;
    Z sum = {};
    for (int j=0; j<warps; ++j)
        sum = sum + partial[((i/size)*warps+j)*size+i%size];
    out[i] = sum;
}
