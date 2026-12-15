// FP64 IPT triple convolution and central Hilbert transform.
using Z = double2;

__device__ __forceinline__ Z multiply(Z a, Z b) {
    return {a.x*b.x-a.y*b.y, a.x*b.y+a.y*b.x};
}
__device__ __forceinline__ Z conjugate(Z a) {
    return {a.x, -a.y};
}

extern "C" __global__ void pack_spectra(const double* rho, const double* f,
                                         int n, int a, int b, Z* packed) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= a*b) return;
    int j = (i % b)*a + i/b;
    if (j < n) {
        double weight = rho[j], filled = f[j];
        packed[i] = {weight*filled, weight*(1.-filled)};
    } else {
        packed[i] = {0., 0.};
    }
}

// Transpose a batch of b-point transforms into rows of a points. The
// Cooley-Tukey twiddle depends on the original row and column.
extern "C" __global__ void twiddle_forward(const Z* in, const Z* twiddle,
                                            int a, int b, Z* out) {
    __shared__ Z tile[16][17];
    int row = blockIdx.y*16, col = blockIdx.x*16;
    int x = threadIdx.x, y = threadIdx.y;
    if (row+y < a && col+x < b) {
        int i = (row+y)*b + col+x;
        tile[y][x] = multiply(in[i], twiddle[i]);
    }
    __syncthreads();
    if (col+y < b && row+x < a) {
        out[(col+y)*a + row+x] = tile[x][y];
    }
}

extern "C" __global__ void convolve(const Z* packed, const Z* phase, const Z* kk,
                                     int a, int b, Z* out) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= a*b) return;
    int row = i/a, col = i%a;
    int frequency = row + b*col;
    int mirror = frequency ? a*b-frequency : 0;
    Z p = packed[i], q = conjugate(packed[(mirror % b)*a + mirror/b]);
    Z plus = {.5*(p.x+q.x), .5*(p.y+q.y)};
    Z minus = {.5*(p.y-q.y), .5*(q.x-p.x)};
    Z v = multiply(multiply(plus, plus), conjugate(minus));
    Z u = multiply(multiply(minus, minus), conjugate(plus));
    Z c = multiply({v.x+u.x, v.y+u.y}, phase[frequency]);

    // Multiplying by H+i packs the Hilbert transform and convolution
    // in the real and imaginary parts of one inverse FFT.
    Z h = kk[frequency];
    out[i] = multiply(c, {h.x, h.y+1.});
}

extern "C" __global__ void twiddle_inverse(const Z* in, const Z* twiddle,
                                            int a, int b, Z* out) {
    __shared__ Z tile[16][17];
    int row = blockIdx.y*16, col = blockIdx.x*16;
    int x = threadIdx.x, y = threadIdx.y;
    if (row+y < b && col+x < a) {
        tile[y][x] = in[(row+y)*a + col+x];
    }
    __syncthreads();
    if (col+y < a && row+x < b) {
        int i = (col+y)*b + row+x;
        out[i] = multiply(tile[x][y], conjugate(twiddle[i]));
    }
}

extern "C" __global__ void unpack_spectra(const Z* packed, int n, int a, int b,
                                           double* re, double* im) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    int j = i + n - 1;
    Z v = packed[(j % a)*b + j/a];
    re[j] = v.x;
    im[j] = fmin(v.y, 0.);
}
