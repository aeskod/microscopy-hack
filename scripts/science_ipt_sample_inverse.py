"""Infer triples from STM spectra and verify transfer across scans, filling blocks and grids."""
import argparse
from contextlib import ExitStack
import csv
import gzip
import io
from pathlib import Path

import numpy as np

from cascade_science.periodic_spectra import baselines, blocks, losses, normalized
from cascade_science.sample_inverse import estimate, common, pool, METHODS
from cascade_science.tunnel_transfer import Band
from science_ipt_impact import fetch
from science_ipt_observable_bank import ENERGY, NU
from science_ipt_qmc_data import checked, finish, record, read_stm
from science_ipt_stm_original import verify, device_b
from science_ipt_stm_predict import SETTINGS, sampling, state_bank
from science_ipt_stm_repeat import AXES, INSTRUMENT, from_scan, operator, settings, signal
from science_ipt_tunnel_transfer import observed

LEVELS = ["cpu", "fp64", "quarter", "eighth", "narrow", "device6_hybrid_retry", "device6_quarter"]
CHANNELS = {"f": 0., "mix": .1, "fc": 1.}


class Tables:
    def __init__(self, stack, path):
        self.stack = stack
        self.path = path
        self.writers = {}

    def add(self, table, row):
        if table not in self.writers:
            f = self.stack.enter_context(gzip.GzipFile(self.path/(table+".csv.gz"), "xb",
                                                      compresslevel=3, mtime=0))
            stream = self.stack.enter_context(io.TextIOWrapper(f, encoding="utf-8", newline=""))
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            self.writers[table] = writer
        self.writers[table].writerow(row)


def scenes(raw, folder, repeat, w, files, short):
    signals = {}
    if short:
        idx = np.arange(12, 36)
        step = checked(repeat, files)["step"]
        raw = dict(raw, b=device_b(folder), a=raw["oh"])
        x = NU[idx]
        ks = ("low", "high", "b", "a")
        proj = {k: from_scan(raw[k], w, step, "wab".replace(INSTRUMENT[k], "")) for k in ks}
        for key, axes in settings():
            if all(raw[k]["gate"][0] <= axes[k][0]-axes[k][1]*x.max()
                   and raw[k]["gate"][-1] >= axes[k][0]-axes[k][1]*x.min() for k in ks):
                signals[key] = {k: signal(raw[k], proj[k], x, axes[k]) for k in ks}
        with np.load(repeat/"profiles.npz", allow_pickle=False) as f:
            if not (np.array_equal(x, f["x"]) and np.array_equal(w, f["e"]) and all(
                    np.allclose(f[k], signals["main"][k], atol=1.e-13, rtol=1.e-11) for k in ks)):
                raise ArithmeticError("Changed registration or response")
        return idx, operator(ENERGY, w, step, "ab"), signals
    idx = np.arange(2, 38)
    for key in ("main", "oh35"):
        signals[key] = observed(NU[idx], SETTINGS[key], raw)
    return idx, sampling(ENERGY, SETTINGS["main"], oh=False)[0], signals


def ranked(out, base, names, params, ok, good, label, score, gain):
    ids = np.argsort(score, kind="stable")
    count = int(np.sum(score <= score[ids[0]]*1.05+1.e-14))
    near = ids[:count]
    candidates = np.array(names)
    bound = params[near]
    for j, i in enumerate(ids):
        out.add("scores", dict(**base, target=label, rank=j+1, winner=names[i], mse=score[i],
                               gain=gain[i] if gain is not None else None,
                               verified=int(ok[i].sum()), passed=int(good[i].sum())))
    constrained = [i for i in ids if params[i, 0] == 1.06]
    lead = ids[0]
    out.add("leaders", dict(**base, target=label, winner=names[lead], theta=params[lead, 0],
                            eps=params[lead, 1], w0w1=params[lead, 2], loss=score[lead],
                            gain=gain[lead] if gain is not None else None, second=names[ids[1]],
                            runner=score[ids[1]], known=names[constrained[0]],
                            loss_known=score[constrained[0]], verified=int(ok[lead].sum()),
                            passed=int(good[lead].sum()), close=count,
                            theta_min=bound[:, 0].min(), theta_max=bound[:, 0].max(),
                            eps_min=bound[:, 1].min(), eps_max=bound[:, 1].max(),
                            w_min=bound[:, 2].min(), w_max=bound[:, 2].max(),
                            candidates=" ".join(candidates[near])))
    return lead, ids[1], constrained[0]


def validate(out, meta, x, w, names, y, z, fits, ok, good, method):
    metric = "ordinary" if method in ("shape", "difference") else "log"
    for fold, (tr, te) in enumerate(blocks(len(x), count=4)):
        for target, truth in y.items():
            block = dict(**meta, target=target, metric=metric, method=method, fold=fold)

            def score(source, i, pred, g=None):
                row = dict(**block, source=source, winner=names[i] if i is not None else "",
                           gain=g, verified=int(ok[i, te].sum()) if i is not None else None,
                           passed=int(good[i, te].sum()) if i is not None else None)
                out.add("blocks", dict(**row, **losses(truth, pred, te, x)))
            test = estimate(x, truth, z, tr, method)
            j = int(np.argmin(test.error))
            score("local", j, test.predicted[j], test.gain[j])
            for source, info in fits.items():
                if source == target or source == "joint" and target in ("low", "b"):
                    continue
                j = info[0]
                score("from_"+source, j, test.predicted[j], test.gain[j])
            if method not in ("shape", "static"):
                continue
            for k, data in baselines(x, truth, tr).items():
                score("base_"+k, None, data)
            for k, v in y.items():
                if k == target:
                    continue
                score("copy_"+k, None, v)
                alt = estimate(x, truth, v[None], tr, "gain0")
                score("scaled_"+k, None, alt.predicted[0], alt.gain[0])


def process(out, meta, x, w, names, params, targets, z, ok, good, *, blocks_enabled):
    ordinary = {k: normalized(v, w) for k, v in targets.items()}
    band = Band.interval(w, 0., w[-1])
    logs = {k: band.transform(v) for k, v in targets.items() if np.min(v) > 0}
    if not logs or not (z > 0).all():
        raise ValueError("Invalid logarithmic support")
    if set(logs) != set(targets):
        print("Nonpositive data omitted in log fits", meta["calibration"], set(targets)-set(logs))
    trans = (normalized(z, w), band.transform(z))
    rows = np.arange(len(x))
    for method in METHODS:
        m = int(method not in ("shape", "difference"))
        y, candidates = (ordinary, logs)[m], trans[m]
        base = dict(**meta, method=method)
        leaders, errors = {}, {}
        for label, signal in y.items():
            test = estimate(x, signal, candidates, rows, method)
            errors[label] = test.error
            idx = ranked(out, base, names, params, ok, good, label, test.error, test.gain)
            leaders[label] = idx
            if meta["calibration"] == "main":
                for opponent, j in zip(("runner", "known"), idx[1:], strict=True):
                    for entry in common(x, signal, candidates, ok, good, idx[0], j, method):
                        out.add("common", dict(**base, target=label, opponent=opponent,
                                               name=names[idx[0]], alternative=names[j], **entry))
        if "b" in y and "low" in y:
            joint = pool([errors["low"], errors["b"]])
            leaders["joint"] = ranked(out, base, names, params, ok, good, "joint", joint, None)
        if blocks_enabled:
            validate(out, meta, x, w, names, y, candidates, leaders, ok, good, method)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--sources", type=Path, default=Path("outputs/primary/stm"))
    ap.add_argument("--repeat", type=Path, default=Path("outputs/oh_transfer"))
    ap.add_argument("--banks", nargs="+", type=Path, default=[Path("outputs/instruments"),
                    Path("outputs/instruments6_quarter"), Path("outputs/instruments6_hybrid")])
    ap.add_argument("--levels", nargs="+", default=LEVELS)
    ap.add_argument("--channels", nargs="+", choices=CHANNELS, default=list(CHANNELS))
    ap.add_argument("--calibration", choices=["all", "core", "extra"], default="all")
    args = ap.parse_args()
    names, params, paths, files = fetch(args.banks)
    files.update(verify(args.sources))
    raw = read_stm(files)
    w = SETTINGS["main"].energy
    data = {"common": scenes(raw, args.sources, args.repeat, w, files, True),
            "wide": scenes(raw, args.sources, args.repeat, w, files, False)}
    record(args.out, files, levels=args.levels, channels=CHANNELS, selected=args.channels,
           axes=AXES, designs=dict(settings()), grids={k: NU[v[0]].tolist() for k, v in data.items()},
           energy=w.tolist(), buffer=2, blocks=4, methods=METHODS, calibration=args.calibration,
           missing={k: list(v[2]) for k, v in data.items()})
    with ExitStack() as stack:
        out = Tables(stack, args.out)
        for scope, (at, op, observations) in data.items():
            for level in args.levels:
                v, ok, margin, present = state_bank(paths[level], at)
                if not present.all():
                    raise ValueError(f"Need all nominal rows on {level}")
                good = ok & (margin >= -1.e-5)
                profiles = v@op.T
                for label in args.channels:
                    mix = CHANNELS[label]
                    z = profiles[:, :, 0]+mix*profiles[:, :, 1]
                    for calibration, truth in observations.items():
                        core = calibration in ("main", "oh35", "oh37", "ticks", "same_figure")
                        if args.calibration != "all" and core != (args.calibration == "core"):
                            continue
                        meta = dict(scope=scope, calibration=calibration, level=level, channel=label)
                        process(out, meta, NU[at], w, names, params, truth, z, ok, good,
                                blocks_enabled=True)
                print(scope, level, flush=True)
    finish(args.out)


if __name__ == "__main__":
    main()
