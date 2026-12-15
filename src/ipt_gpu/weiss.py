"""Record the device-resident FP64 Weiss-field root search."""

import cupy as cp


kernel_names = ["weiss_near", "weiss_far", "weiss_refine", "weiss_finish"]


class Weiss:
    def __init__(self, kernels, scan, p, rho):
        base, weights, occupied, xs, n, values = scan
        self.kernels = kernels
        self.tiles = (int(n) + 63) // 64
        self.trials = cp.empty((max(60, self.tiles), 2), dtype=cp.float64)
        self.work = cp.zeros(16, dtype=cp.float64)
        self.near = (*scan, p, self.trials, self.work)
        self.far = (*scan, p, self.work)
        self.finish = (base, weights, occupied, n, p, rho, self.work)
        self.refine = (*self.finish, self.trials)

    def record(self):
        kernels = self.kernels
        kernels["weiss_near"]((60,), (128,), self.near)
        kernels["weiss_far"]((141,), (256,), self.far)
        for _ in range(8):
            kernels["weiss_refine"]((self.tiles,), (32,), self.refine)
        kernels["weiss_finish"]((1,), (512,), self.finish)
