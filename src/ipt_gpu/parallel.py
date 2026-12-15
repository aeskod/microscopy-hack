"""Concurrent independent DMFT points, each with its own captured CUDA graphs."""
from threading import local

import cupy as cp

from .resident import Resident, _HEADER, _LIMIT, _TRIALS, _grid, _initialize, _result

_cache = local()
_TOL_SIG, _TOL_DM = 5e-3, 5e-4
_MAX_STREAMS = 40
_INPUT_CHUNK = 6


def pool(T, sample_len, wmax, dw, eta_s, maxit, count):
    """Bound memory use per device/thread even when a sweep has many points."""
    w, beta = _grid(T, wmax, dw, eta_s, maxit)
    key = cp.cuda.Device().id, T, sample_len, wmax, dw
    if getattr(_cache, "key", None) != key:
        _cache.workspaces = []
        _cache.key = key
    slots = _cache.workspaces
    size = min(count, _MAX_STREAMS)
    while len(slots) < size:
        slots.append(Resident(sample_len, w, beta, 1., True, True))
    return w, beta, slots[:size]


def _download(ws, length):
    rt = cp.cuda.runtime
    rt.memcpyAsync(ws.host.ctypes.data, ws.buf.data.ptr, length*8, rt.memcpyDeviceToHost, ws.stream.ptr)


def _advance(active, steps):
    # Interleave launches across streams. Nothing on one stream reads another
    # stream's progress, even for a secant search that takes several replays.
    for _ in range(steps):
        for ws, _ in active:
            ws.graph.launch(ws.stream)
    for ws, _ in active:
        _download(ws, _HEADER)


def solve_group(targets, load, *, T, sample_len, wmax, dw, eta, eta_s, maxit, mix, on_result):
    """Report each completed point while other streams continue to iterate.

    The callback receives the target and either an owned result or a numerical
    exception for the sweep's ordinary retry policy. Invalid inputs abort.
    """
    w, beta, slots = pool(T, sample_len, wmax, dw, eta_s, maxit, len(targets))
    active = list(zip(slots, targets, strict=True))
    rt = cp.cuda.runtime
    try:
        remaining = ((32+_TRIALS-1)//_TRIALS)*maxit
        steps = min(4, remaining)
        # Submit the first iterations as seeds arrive. GPU work overlaps
        # parsing the remaining input files and preparing the host state.
        for start in range(0, len(active), _INPUT_CHUNK):
            chunk = active[start:start+_INPUT_CHUNK]
            seeds = load([target for _, target in chunk])
            for (ws, target), seed in zip(chunk, seeds, strict=True):
                alphas = _initialize(ws, target, seed, w, beta, 1., maxit, _TOL_SIG, _TOL_DM, eta)
                alphas.fill(mix)
                rt.memcpyAsync(ws.buf.data.ptr, ws.host.ctypes.data, (ws.size-_LIMIT+maxit)*8,
                               rt.memcpyHostToDevice, ws.stream.ptr)
            _advance(chunk, steps)
        while active:
            remaining -= steps
            done, todo = [], []
            for ws, target in active:
                ws.stream.synchronize()
                if ws.host[11] != 2:
                    todo.append((ws, target))
                elif ws.host[16]:
                    on_result(target, FloatingPointError(f"GPU solver error {int(ws.host[16])}"))
                else:
                    it = int(ws.host[14])
                    ws.final_graph.launch(ws.stream)
                    _download(ws, ws.size + 8*ws.n + 10*it)
                    done.append((ws, target, it))
            active = todo
            if active:
                if remaining <= 0:
                    raise RuntimeError("CUDA solver exceeded its iteration budget")
                steps = min(remaining, 2)
                _advance(active, steps)
            for ws, target, it in done:
                ws.stream.synchronize()
                try:
                    result = _result(ws, it, w, beta, T, sample_len, 1., eta, eta_s,
                                     (mix, mix), _TOL_SIG, _TOL_DM, False)
                except FloatingPointError as exc:
                    result = exc
                on_result(target, result)
    except BaseException:
        # A failed callback must not let the next sweep reuse a pinned buffer
        # still being written by a previous device-to-host copy.
        for ws in slots:
            ws.stream.synchronize()
        raise
