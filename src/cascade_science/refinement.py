"""Small transparent decision rule for spending extra iterations on a fixed budget."""
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class Region:
    size: int
    hits: int
    field: int = -1
    limit: float = 0.
    lower: "Region | None" = None
    upper: "Region | None" = None

    def record(self):
        return asdict(self)

    def risk(self, values):
        if self.field < 0:
            return np.full(len(values), self.hits/self.size)
        use = values[:, self.field] <= self.limit
        result = np.empty(len(use))
        result[use] = self.lower.risk(values[use])
        result[~use] = self.upper.risk(values[~use])
        return result


def train(values, hits, depth=3, min_leaf=30):
    """Greedy binary Gini splitting, forbidding small leaves, gaps within ties and nonfinite data."""
    x, y = np.asarray(values, float), np.asarray(hits, bool)
    if (x.ndim != 2 or y.shape != (len(x),) or not x.size or min_leaf < 1 or depth < 0
            or not np.all(np.isfinite(x))):
        raise ValueError("Invalid training set or tree configuration")

    def node(a, b, levels):
        n, m = len(b), int(b.sum())
        if levels == 0 or m in (0, n) or n < 2*min_leaf:
            return Region(n, m)
        score, split = m*m/n+1.e-12, None
        for j in range(a.shape[1]):
            idx = np.argsort(a[:, j], kind="stable")
            col = a[idx, j]
            i = np.flatnonzero(col[1:] > col[:-1])+1
            i = i[(i >= min_leaf) & (n-i >= min_leaf)]
            if len(i):
                k = np.cumsum(b[idx])[i-1].astype(float)
                purity = k*k/i+(m-k)**2/(n-i)
                where = int(np.argmax(purity))
                if purity[where] > score:
                    t = i[where]
                    cut = float(.5*col[t-1]+.5*col[t])
                    split = j, cut if cut < col[t] else float(col[t-1])
                    score = float(purity[where])
        if split is None:
            return Region(n, m)
        j, cut = split
        subset = a[:, j] <= cut
        return Region(n, m, j, cut, node(a[subset], b[subset], levels-1),
                      node(a[~subset], b[~subset], levels-1))

    return node(x, y, depth)


def budget_threshold(risk, budget=.2):
    """Accept only risks strictly above the cutoff. Never split a tie to meet the budget."""
    y = np.asarray(risk, float)
    if y.ndim != 1 or not y.size or not 0 <= budget < 1 or not np.isfinite(y).all():
        raise ValueError("Invalid risk or budget")
    return float(np.sort(y)[-1-int(len(y)*budget)])
