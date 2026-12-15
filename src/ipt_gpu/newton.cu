// Extends the nearest-root Weiss scan without changing the Brent recurrence.
namespace {

constexpr int middle_first = 56;
constexpr int middle_last = 105;
constexpr int middle_size = middle_last - middle_first + 1;
constexpr int extra_shifts = middle_size - weiss_near_size;

DEV void select_middle(const double* xs, const volatile double* values, double* state, WeissWork* work) {
    __shared__ WeissInterval partial[2];
    const int tid = threadIdx.x;
    const int shift = tid + middle_first;
    const double target = state[0];
    if (tid < 64) {
        const WeissInterval candidate = tid < middle_size - 1
            ? weiss_crossing(xs, shift, values[shift] - target, values[shift + 1] - target)
            : weiss_missing();
        const WeissInterval best = weiss_nearest(candidate);
        if (tid % 32 == 0) partial[tid / 32] = best;
    }
    __syncthreads();
    if (tid < 32) {
        const WeissInterval best = weiss_nearest(tid < 2 ? partial[tid] : weiss_missing());
        if (tid == 0) {
            work->arrivals = 0;
            if (best.index != weiss_scan_size) {
                work->needs_far = 0;
                weiss_start(xs, values[best.index] - target, values[best.index + 1] - target,
                            best.index, work->brent, work->search);
                state[3] = work->search.status;
            }
        }
    }
}

} // namespace

extern "C" __global__ void weiss_middle(const Z* __restrict__ base, const double* __restrict__ weights,
        const double* __restrict__ occupied, const double* __restrict__ xs, int nw,
        volatile double* __restrict__ values, double* __restrict__ state, WeissWork* __restrict__ work) {
    if (!work->needs_far) return;
    constexpr int threads = 256;
    static_assert(extra_shifts == 30);
    const int pos = middle_first + blockIdx.x;
    const int i_shift = pos < weiss_near_first ? pos : pos + weiss_near_size;
    const double shift = xs[i_shift];
    WeissSums sums{};
    for (int i = threadIdx.x; i < nw; i += threads) {
        const double value = weiss_spectrum(base[i], shift);
        sums.total += value * weights[i];
        sums.occupied += value * occupied[i];
    }
    __shared__ WeissSums partial[threads / 32];
    __shared__ bool last;
    sums = weiss_reduce<threads / 32>(sums, partial);
    if (threadIdx.x == 0) {
        values[i_shift] = weiss_occupation(sums);
        last = weiss_arrived(work);
    }
    __syncthreads();
    if (last) select_middle(xs, values, state, work);
}
