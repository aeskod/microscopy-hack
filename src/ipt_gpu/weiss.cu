// Appended to symmetric.cu, which supplies Z, DEV and sum32.
namespace {

constexpr int weiss_scan_size = 161;
constexpr int weiss_threads = 512;
constexpr int weiss_segments = 8;
constexpr int weiss_near_first = 71;
constexpr int weiss_near_size = 20;
constexpr int weiss_tile = 64;
constexpr double weiss_pi = 3.14159265358979323846;

struct WeissSums {
    double total, occupied;
};

DEV double weiss_spectrum(Z base, double shift) {
    const double x = base.x + shift;
    const double denominator = x * x + base.y * base.y;
    double value;
    if (denominator > 0x1p-1022 && denominator < 0x1p1021) {
        double inverse;
        asm("rcp.approx.ftz.f64 %0, %1;" : "=d"(inverse) : "d"(denominator));
        // Refine the hardware seed, then correct the quotient to FP64 precision.
        inverse = fma(inverse, fma(-denominator, inverse, 1.0), inverse);
        value = inverse * base.y;
        value = fma(inverse, fma(-denominator, value, base.y), value);
    } else {
        value = base.y / denominator;
    }
    // Preserve NaNs for the root solver to diagnose.
    return value < 0.0 ? 0.0 : value;
}

DEV double weiss_occupation(WeissSums sums) {
    // The sums omit 1/pi, so the reference's spectral weight floor scales too.
    return sums.occupied / fmax(sums.total, weiss_pi * 1e-12);
}

template<int Warps>
DEV WeissSums weiss_reduce(WeissSums sums, WeissSums* partial) {
    const int tid = threadIdx.x;
    sums = {sum32(sums.total), sum32(sums.occupied)};
    if (tid % 32 == 0) partial[tid / 32] = sums;
    __syncthreads();
    if (tid < 32) {
        sums = tid < Warps ? partial[tid] : WeissSums{};
        sums = {sum32(sums.total), sum32(sums.occupied)};
    }
    return sums;
}

struct WeissInterval {
    double distance;
    int index;
};

DEV WeissInterval weiss_missing() {
    return {__longlong_as_double(0x7ff0000000000000LL), weiss_scan_size};
}

DEV WeissInterval weiss_crossing(const double* xs, int i, double left, double right) {
    const bool crossing = (left < 0.0) != (right < 0.0) || (left > 0.0) != (right > 0.0)
                       || isnan(left) || isnan(right);
    return crossing ? WeissInterval{fabs(xs[i]), i} : weiss_missing();
}

DEV WeissInterval weiss_nearest(WeissInterval current) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        const double distance = __shfl_down_sync(0xffffffff, current.distance, offset);
        const int index = __shfl_down_sync(0xffffffff, current.index, offset);
        if (distance < current.distance || (distance == current.distance && index < current.index)) {
            current = {distance, index};
        }
    }
    return current;
}

struct WeissSearch {
    double shift;
    int status;
    bool done;
};

struct WeissBrent {
    double x_prev, x_cur, x_bracket;
    double f_prev, f_cur, f_bracket;
    double step_prev, step_cur;

    DEV void advance(WeissSearch& search) {
        if (f_prev != 0.0 && f_cur != 0.0 && signbit(f_prev) != signbit(f_cur)) {
            x_bracket = x_prev;
            f_bracket = f_prev;
            step_prev = step_cur = x_cur - x_prev;
        }
        if (fabs(f_bracket) < fabs(f_cur)) {
            x_prev = x_cur;
            x_cur = x_bracket;
            x_bracket = x_prev;
            f_prev = f_cur;
            f_cur = f_bracket;
            f_bracket = f_prev;
        }

        // Match the reference Brent tolerance and its interpolation acceptance.
        const double delta = 0.5 * (1e-7 + 0x1p-50 * fabs(x_cur));
        const double bisect = 0.5 * (x_bracket - x_cur);
        if (f_cur == 0.0 || fabs(bisect) < delta) {
            search.shift = x_cur;
            search.done = true;
            return;
        }

        double trial = 0.0;
        bool interpolate = fabs(step_prev) > delta && fabs(f_cur) < fabs(f_prev);
        if (interpolate) {
            if (x_prev == x_bracket) {
                trial = -f_cur * (x_cur - x_prev) / (f_cur - f_prev);
            } else {
                const double previous_slope = (f_prev - f_cur) / (x_prev - x_cur);
                const double bracket_slope = (f_bracket - f_cur) / (x_bracket - x_cur);
                trial = -f_cur * (f_bracket * bracket_slope - f_prev * previous_slope)
                      / (bracket_slope * previous_slope * (f_bracket - f_prev));
            }
            interpolate = 2.0 * fabs(trial) < fmin(fabs(step_prev), 3.0 * fabs(bisect) - delta);
        }
        step_prev = interpolate ? step_cur : bisect;
        step_cur = interpolate ? trial : bisect;
        x_prev = x_cur;
        f_prev = f_cur;
        x_cur += fabs(step_cur) > delta ? step_cur : copysign(delta, bisect);
        search.shift = x_cur;
    }
};

struct WeissWork {
    WeissBrent brent;
    WeissSearch search;
    int needs_far, arrivals, iterations, finished;
};
static_assert(sizeof(WeissWork) <= 16 * sizeof(double));

DEV void weiss_start(const double* xs, double left, double right, int i,
                     WeissBrent& brent, WeissSearch& search) {
    search = {0.0, 0, false};
    if (!isfinite(left) || !isfinite(right)) {
        search.status = 2;
    } else if (left == 0.0 || right == 0.0) {
        search.shift = xs[left == 0.0 ? i : i + 1];
        search.done = true;
    } else {
        brent = {xs[i], xs[i + 1], 0.0, left, right, 0.0, 0.0, 0.0};
        brent.advance(search);
    }
}

DEV void weiss_update(WeissSums sums, double target, int iteration, WeissBrent& brent, WeissSearch& search) {
    brent.f_cur = weiss_occupation(sums) - target;
    if (!isfinite(brent.f_cur) || iteration == 100) {
        search.status = 2;
        search.done = true;
    } else {
        brent.advance(search);
    }
}

DEV void weiss_result(WeissSums sums, double shift, double* state) {
    const double n0 = sums.occupied / sums.total;
    if (isfinite(n0) && isfinite(sums.total) && sums.total > 0.0) {
        state[1] = shift;
        state[2] = n0;
        state[3] = 0.0;
    } else {
        state[3] = 2.0;
    }
}

struct WeissPoint {
    Z base;
    double weight, occupied;
};

template<bool Cache, bool Output>
DEV WeissSums weiss_sums(const WeissPoint* points, const Z* base, const double* weights,
                         const double* occupied, int nw, double shift, double* rho) {
    const int tid = threadIdx.x;
    WeissSums sums{};
    if constexpr (Cache) {
        #pragma unroll
        for (int k = 0; k < weiss_segments; ++k) {
            const int i = tid + k * weiss_threads;
            if (i < nw) {
                const WeissPoint point = points[k];
                const double value = weiss_spectrum(point.base, shift);
                sums.total += value * point.weight;
                sums.occupied += value * point.occupied;
                if constexpr (Output) rho[i] = value / weiss_pi;
            }
        }
    } else {
        for (int i = tid; i < nw; i += weiss_threads) {
            const double value = weiss_spectrum(base[i], shift);
            sums.total += value * weights[i];
            sums.occupied += value * occupied[i];
            if constexpr (Output) rho[i] = value / weiss_pi;
        }
    }
    return sums;
}

template<bool Cache>
DEV void weiss_solve(const Z* base, const double* weights, const double* occupied, int nw,
                     double target, WeissBrent& brent, WeissSearch& search, WeissSums* partial,
                     double* state, double* rho, int first_iteration = 1) {
    const int tid = threadIdx.x;
    WeissPoint points[Cache ? weiss_segments : 1];
    if constexpr (Cache) {
        #pragma unroll
        for (int k = 0; k < weiss_segments; ++k) {
            const int i = tid + k * weiss_threads;
            if (i < nw) points[k] = {base[i], weights[i], occupied[i]};
        }
    }
    for (int iteration = first_iteration; !search.done; ++iteration) {
        const WeissSums local = weiss_sums<Cache, false>(points, base, weights, occupied,
                                                        nw, search.shift, rho);
        const WeissSums sums = weiss_reduce<weiss_threads / 32>(local, partial);
        if (tid == 0) weiss_update(sums, target, iteration, brent, search);
        __syncthreads();
    }
    if (search.status != 0) {
        if (tid == 0) state[3] = search.status;
        return;
    }

    const WeissSums local = weiss_sums<Cache, true>(points, base, weights, occupied, nw, search.shift, rho);
    const WeissSums sums = weiss_reduce<weiss_threads / 32>(local, partial);
    if (tid == 0) weiss_result(sums, search.shift, state);
}

constexpr int weiss_near_parts = 3;

DEV void weiss_near_select(const double* xs, int nw, volatile double* buf, double* state,
        volatile WeissSums* trials, WeissWork* work) {
    constexpr int parts = weiss_near_parts;
    const int lane = threadIdx.x;
    double left = 0.0;
    if (lane < weiss_near_size) {
        WeissSums sums{};
        #pragma unroll
        for (int tile = 0; tile < parts; ++tile) {
            sums.total += trials[parts * lane + tile].total;
            sums.occupied += trials[parts * lane + tile].occupied;
        }
        const double value = weiss_occupation(sums);
        buf[weiss_near_first + lane] = value;
        left = value - state[0];
    }
    const double right = __shfl_down_sync(0xffffffff, left, 1);
    const WeissInterval best = weiss_nearest(lane < weiss_near_size - 1
        ? weiss_crossing(xs, weiss_near_first + lane, left, right) : weiss_missing());
    const int selected = __shfl_sync(0xffffffff, best.index, 0);
    const int selected_lane = selected == weiss_scan_size ? 0 : selected - weiss_near_first;
    const double selected_left = __shfl_sync(0xffffffff, left, selected_lane);
    const double selected_right = __shfl_sync(0xffffffff, right, selected_lane);
    if (lane == 0) {
        state[1] = state[2] = __longlong_as_double(0x7ff8000000000000LL);
        work->arrivals = work->iterations = work->finished = 0;
        work->needs_far = 0;
        work->search = {0.0, 0, false};
        if (nw <= 0 || !isfinite(state[0])) {
            work->search.status = 2;
            state[3] = 2.0;
        } else if (selected == weiss_scan_size) {
            work->needs_far = 1;
        } else {
            weiss_start(xs, selected_left, selected_right, selected, work->brent, work->search);
            state[3] = work->search.status;
        }
    }
}

DEV void weiss_far_select(const double* xs, const volatile double* buf, double* state, WeissWork* work) {
    constexpr int warps = (weiss_scan_size - 1) / 32;
    __shared__ WeissInterval intervals[warps];
    const int tid = threadIdx.x;
    const double target = state[0];
    if (tid < weiss_scan_size - 1) {
        const WeissInterval best = weiss_nearest(weiss_crossing(xs, tid, buf[tid] - target, buf[tid + 1] - target));
        if (tid % 32 == 0) intervals[tid / 32] = best;
    }
    __syncthreads();
    if (tid < 32) {
        const int i = weiss_nearest(tid < warps ? intervals[tid] : weiss_missing()).index;
        if (tid == 0) {
            work->arrivals = 0;
            if (i == weiss_scan_size) work->search.status = 1;
            else weiss_start(xs, buf[i] - target, buf[i + 1] - target, i, work->brent, work->search);
            state[3] = work->search.status;
        }
    }
}

// The last block may consume all partials after every publishing thread has
// made its writes visible. Work is zero-initialized and each stage resets arrivals.
DEV bool weiss_arrived(WeissWork* work) {
    __threadfence();
    return atomicAdd(&work->arrivals, 1) == gridDim.x - 1;
}

}  // namespace

extern "C" __global__ void weiss_near(const Z* base, const double* weights, const double* occupied,
        const double* xs, int nw, volatile double* buf, double* state,
        volatile WeissSums* trials, WeissWork* work) {
    constexpr int threads = 128;
    // An incomplete or stopped outer iteration passes a nonfinite target.
    if(!isfinite(state[0])) {
        if(!threadIdx.x && !blockIdx.x) {
            work->needs_far=0;
            work->finished=1;
            state[3]=2.;
        }
        return;
    }
    constexpr int parts = weiss_near_parts;
    __shared__ WeissSums partial[threads / 32];
    const double shift = xs[weiss_near_first + blockIdx.x / parts];
    WeissSums sums{};
    for (int i = (blockIdx.x % parts) * threads + threadIdx.x; i < nw; i += threads * parts) {
        const double value = weiss_spectrum(base[i], shift);
        sums.total += value * weights[i];
        sums.occupied += value * occupied[i];
    }
    sums = weiss_reduce<threads / 32>(sums, partial);
    const int tid = threadIdx.x;
    if (tid < 32) {
        bool last = false;
        if (tid == 0) {
            trials[blockIdx.x].total = sums.total;
            trials[blockIdx.x].occupied = sums.occupied;
            last = weiss_arrived(work);
        }
        if (__shfl_sync(0xffffffff, int(last), 0)) weiss_near_select(xs, nw, buf, state, trials, work);
    }
}

extern "C" __global__ void weiss_far(const Z* base, const double* weights, const double* occupied,
        const double* xs, int nw, volatile double* buf, double* state, WeissWork* work) {
    if (!work->needs_far) return;
    constexpr int threads = 256;
    __shared__ WeissSums partial[threads / 32];
    __shared__ bool last;
    const int i_shift = blockIdx.x < weiss_near_first ? blockIdx.x : blockIdx.x + weiss_near_size;
    const double shift = xs[i_shift];
    WeissSums sums{};
    for (int i = threadIdx.x; i < nw; i += threads) {
        const double value = weiss_spectrum(base[i], shift);
        sums.total += value * weights[i];
        sums.occupied += value * occupied[i];
    }
    sums = weiss_reduce<threads / 32>(sums, partial);
    if (threadIdx.x == 0) {
        buf[i_shift] = weiss_occupation(sums);
        last = weiss_arrived(work);
    }
    __syncthreads();
    if (last) weiss_far_select(xs, buf, state, work);
}

extern "C" __global__ void weiss_refine(const Z* __restrict__ base, const double* __restrict__ weights,
        const double* __restrict__ occupied, int nw, double* __restrict__ state, double* __restrict__ rho,
        WeissWork* __restrict__ work, volatile WeissSums* __restrict__ trials) {
    if (work->search.status || work->finished) return;
    const bool output = work->search.done;
    const double shift = work->search.shift;
    const int tid = threadIdx.x;
    WeissSums sums{};
    #pragma unroll
    for (int offset = 0; offset < weiss_tile; offset += 32) {
        const int i = weiss_tile * blockIdx.x + tid + offset;
        if (i < nw) {
            const double value = weiss_spectrum(base[i], shift);
            sums.total += value * weights[i];
            sums.occupied += value * occupied[i];
            if (output) rho[i] = value / weiss_pi;
        }
    }
    sums = {sum32(sums.total), sum32(sums.occupied)};
    // Publish the tile sums before claiming arrival. The last tile advances
    // Brent, or finalizes the occupation once the root is already known.
    bool last = false;
    if (tid == 0) {
        trials[blockIdx.x].total = sums.total;
        trials[blockIdx.x].occupied = sums.occupied;
        last = weiss_arrived(work);
    }
    if (!__shfl_sync(0xffffffff, int(last), 0)) return;
    sums = {};
    for (int tile = tid; tile < gridDim.x; tile += 32) {
        sums.total += trials[tile].total;
        sums.occupied += trials[tile].occupied;
    }
    sums = {sum32(sums.total), sum32(sums.occupied)};
    if (tid != 0) return;
    work->arrivals = 0;
    if (output) {
        weiss_result(sums, shift, state);
        work->finished = 1;
    } else {
        WeissSearch search = work->search;
        WeissBrent brent = work->brent;
        weiss_update(sums, state[0], ++work->iterations, brent, search);
        work->brent = brent;
        work->search = search;
        state[3] = search.status;
    }
}

extern "C" __global__ __launch_bounds__(weiss_threads) void weiss_finish(const Z* base, const double* weights,
        const double* occupied, int nw, double* state, double* rho, const WeissWork* work) {
    if (work->search.status || work->finished) return;
    __shared__ WeissSums partial[weiss_threads / 32];
    __shared__ WeissSearch search;
    WeissBrent brent;
    if (threadIdx.x == 0) {
        search = work->search;
        if (!search.done) brent = work->brent;
    }
    __syncthreads();
    if (nw <= weiss_threads * weiss_segments) {
        weiss_solve<true>(base, weights, occupied, nw, state[0], brent, search, partial, state, rho,
                          work->iterations + 1);
    } else {
        weiss_solve<false>(base, weights, occupied, nw, state[0], brent, search, partial, state, rho,
                           work->iterations + 1);
    }
}
