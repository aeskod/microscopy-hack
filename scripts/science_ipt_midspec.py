"""Compare the same f midpoint estimator with Rai et al., Zenodo 13378388, Fig. 5b."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from science_ipt_axis import verified
from science_ipt_benchmarks import GRID, rms
from science_ipt_ctcheck import read
from science_ipt_runs import digest, prepare
from science_ipt_weights import write_csv


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--axis", type=Path, default=Path("outputs/axis2"))
    ap.add_argument("--replay", type=Path, default=Path("outputs/replay"))
    ap.add_argument("--qmc", type=Path, default=Path("outputs/qmc"))
    ap.add_argument("--ct", type=Path, default=Path("outputs/ctcheck"))
    a = ap.parse_args()
    src = verified(a.qmc, "Fig5.zip")
    with ZipFile(src) as z:
        n0 = np.loadtxt(z.open("Fig5/n0_from_gtau.dat"))
        occup = np.loadtxt(z.open("Fig5/data_occupations.dat"))
    if not np.allclose(occup[:, 0], n0[:, 0]) or np.any(np.diff(occup[:, 5]) <= 0):
        raise ValueError("Different filling axes")
    inputs = {str(src): digest(src)}

    def tab(path, key, group=None):
        inputs[str(path)] = digest(path)
        records = [r for r in read(path) if not group or
                   (r["series"] == "rai" and r.get("trial", "pooled") == "pooled")]
        points = {float(r["nu"]): r for r in records}
        return (np.array([8*float(points.get(x, {}).get(key, "nan")) for x in GRID]),
                np.array([x in points and points[x].get("verified", "True") == "True" for x in GRID]),
                np.array([8*float(points.get(x, {}).get("se_mid", "nan")) for x in GRID]))

    candidates = {label: tab(a.axis/label/"axis.csv", "midpoint")
                  for label in ("qmc", "qmc1", "qmcback", "qmc_local", "rai")}
    for folder in ("rai", "rai_fine", "rai_k15", "rai_k45"):
        for f in sorted((a.replay/folder).glob("*.csv")):
            candidates[folder+"/"+f.stem] = tab(f, "midpoint")
    candidates["ct_rai"] = tab(a.ct/"checks.csv", "mid", True)
    candidates["ct_lattice"] = tab(a.ct/"projection.csv", "mid_lattice", True)
    prepare(a.out, inputs=inputs, flavors=8, estimator="-beta G(beta/2)/pi")
    common = np.logical_and.reduce([r[1] for r in candidates.values()])
    records, points = [], []
    for achieved in (False, True):
        ref = np.interp(GRID, occup[:, 5 if achieved else 0]-12, n0[:, 1], left=np.nan, right=np.nan)
        for label, (y, ok, se) in candidates.items():
            valid = np.isfinite(ref) & np.isfinite(y)
            for j in np.flatnonzero(valid):
                points.append(dict(achieved=achieved, model=label, nu=GRID[j], ok=ok[j],
                                   ref=ref[j], predicted=y[j], se=se[j]))
            for tag, mask in (("available", valid), ("verified", valid & ok), ("common", valid & common)):
                for region, ix in (("all", GRID >= 0.), ("first", GRID <= 1.), ("higher", GRID > 1.)):
                    use = mask & ix
                    if use.sum() < 3:
                        continue
                    records.append(dict(model=label, group=tag, achieved=achieved, region=region,
                                        count=int(use.sum()), rmse=rms(y[use]-ref[use]),
                                        bias=np.mean(y[use]-ref[use]), max_error=abs(y[use]-ref[use]).max(),
                                        correlation=np.corrcoef(y[use], ref[use])[0, 1]))
    write_csv(a.out/"midpoint.csv", records)
    write_csv(a.out/"points.csv", points)


if __name__ == "__main__":
    main()
