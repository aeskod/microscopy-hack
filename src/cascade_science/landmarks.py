"""Pinning, spectral resets, central depletion and widths on a common filling grid."""
from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks

from .cascade_signal import Features, describe

RULES = {
    "main": (2., .10), "inner": (1., .10), "outer": (3., .10),
    "low": (2., .05), "high": (2., .20), "highest": (2., None),
}


@dataclass(frozen=True)
class Landmarks:
    x: np.ndarray
    features: Features
    pinned: dict
    valid: np.ndarray

    @classmethod
    def measure(cls, x, w, spectra):
        x, w, y = np.asarray(x), np.asarray(w), np.asarray(spectra)
        if not (x.ndim == 1 and y.shape == (len(x), len(w)) and
                np.allclose(np.diff(x), .1, rtol=0., atol=1.e-10) and w[0] == -w[-1]):
            raise ValueError("Require consecutive fillings and a symmetric measured interval")
        f = describe(w, y, width=w[-1])
        ok = np.isfinite(f.area)
        masks = {k: np.zeros(len(x), bool) for k in RULES}
        for i in np.flatnonzero(ok):
            r = y[i]
            p, info = find_peaks(r, prominence=0.)
            height = r.max()
            for k, (edge, threshold) in RULES.items():
                if threshold is None:
                    # At equal global maxima require that all maximizers lie inside.
                    masks[k][i] = np.all(abs(w[r == height]) < edge)
                else:
                    masks[k][i] = np.any((abs(w[p]) < edge) &
                                         (info["prominences"] > threshold*height))
        return cls(x, f, masks, ok)

    def region(self, k, mask, fwhm):
        """Equal masks for both sides. Unobserved intervals contribute no support."""
        x, f = self.x, self.features
        use = np.asarray(mask, bool)
        if use.shape != x.shape or np.any(use & ~self.valid) or fwhm <= 0:
            raise ValueError("Unavailable rows or invalid resolution")
        inside = abs(x-k) <= .5+1.e-10
        selected = inside & use
        pairs = selected[:-1] & selected[1:]
        # J needs one slope on either side, even just outside the region.
        js = pairs & np.r_[False, use[:-2]] & np.r_[use[2:], False]
        xp = (x[:-1]+x[1:])/2
        out = dict(points=int(selected.sum()), steps=int(pairs.sum()), jets=int(js.sum()),
                   complete=bool(inside.sum() == 11 and pairs.sum() == js.sum() == 10))
        for name, flags in self.pinned.items():
            out["pin_"+name] = (np.sum((flags[:-1].astype(float)+flags[1:])[pairs])*.05
                                if pairs.any() else None)

        def extremum(values, keep, axis, *, minval=False):
            t = np.flatnonzero(keep)
            if not len(t):
                return None, None
            i = t[(np.argmin if minval else np.argmax)(values[t])]
            return axis[i], values[i]

        reset, amp = extremum(f.excess, js, xp)
        step, drift = extremum(f.transport, pairs, xp)
        low, minimum = extremum(f.central, selected, x, minval=True)
        maxw, width = extremum(f.width, selected, x)
        minw, narrow = extremum(f.width, selected, x, minval=True)
        resolved = amp is not None and amp > .5*fwhm
        out.update(reset=reset if resolved else None, j_position=reset, amplitude=amp,
                   resolved=resolved, step=step, transport=drift, low=low, central=minimum,
                   central_boundary=bool(low is not None and abs(low-k) >= .5-1.e-10),
                   widest_at=maxw, widest=width, narrowest_at=minw, narrowest=narrow,
                   span=width-narrow if maxw is not None else None)
        return out
