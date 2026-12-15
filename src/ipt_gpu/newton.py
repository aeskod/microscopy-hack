"""Retain Brent's refinement and expand the bracket scan in two stages."""

from .weiss import Weiss, kernel_names as weiss_names


kernel_names = [*weiss_names, "weiss_middle"]


class StagedWeiss(Weiss):
    """Use the middle of the scan before evaluating all far shifts."""

    def record(self):
        kernels = self.kernels
        kernels["weiss_near"]((60,), (128,), self.near)
        kernels["weiss_middle"]((30,), (256,), self.far)
        kernels["weiss_far"]((141,), (256,), self.far)
        for _ in range(8):
            kernels["weiss_refine"]((self.tiles,), (32,), self.refine)
        kernels["weiss_finish"]((1,), (512,), self.finish)
