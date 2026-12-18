"""Paired channel ablations with a fixed physical alignment per reference."""

from dataclasses import replace
from time import perf_counter

import numpy as np
from scipy import fft

from .benchmark import PARAMETERS, _case_result, _report

MODES = {"didv": ("didv",), "current": ("current",), "both": ("didv", "current")}
SIGMA_GATE_V = 0.75
SIGMA_BIAS_MV = 1.0


def lowpass(maps, gate_step, bias_step):
    """Gaussian amplitude response on the last two axes (gate V, bias mV)."""
    ng, nb = maps.shape[-2:]
    # Even extension about the outer pixel faces avoids a jump across the seam.
    extended = np.concatenate((maps, maps[..., ::-1]), axis=-1)
    extended = np.concatenate((extended, extended[..., ::-1, :]), axis=-2)
    fg = fft.fftfreq(2 * ng, d=gate_step)[:, None]
    fb = fft.rfftfreq(2 * nb, d=bias_step)
    radius_sq = (SIGMA_GATE_V * fg) ** 2 + (SIGMA_BIAS_MV * fb) ** 2
    spectrum = fft.rfft2(extended)
    spectrum *= np.exp(-2 * np.pi**2 * radius_sq)
    return fft.irfft2(spectrum)[..., :ng, :nb]


def cosine_scores(maps):
    flat = maps.reshape(len(maps), -1)
    power = np.linalg.norm(flat, axis=1)
    return (flat[1:] @ flat[0]) / (power[0] * power[1:] + 1e-12)


def aligned_maps(search, sample, ranked, use_current):
    indices = {name: i for i, name in enumerate(search.matcher.names)}
    observed = search.observation(sample, use_current)
    return np.stack([observed, *(
        search.aligned_template(indices[c.name], sample["gate"], c.calibration, use_current)
        for c in ranked
    )])


def rank_channel(matcher, sample, channel):
    """Pass only axes and one signal into both alignment and reranking."""
    if channel not in ("didv", "current"):
        raise ValueError(f"Unknown channel: {channel}")
    start = perf_counter()
    single = {key: sample[key] for key in ("gate", "bias", channel)}
    use_current = channel == "current"
    control = matcher.rank(single, method="current" if use_current else "probe")
    split = perf_counter()
    maps = aligned_maps(matcher._physical, single, control, use_current)
    dg = np.mean(np.diff(single["gate"]))
    db = np.mean(np.diff(single["bias"]))
    scores = cosine_scores(lowpass(maps, dg, db))
    filtered = sorted((replace(c, score=float(s)) for c, s in zip(control, scores, strict=True)),
                      key=lambda c: c.score, reverse=True)
    return {"control": (control, split - start), "fft": (filtered, perf_counter() - start)}


def fuse(didv, current):
    """Average dimensionless scores for the same cascade, not the same rank."""
    by_name = {c.name: c.score for c in current}
    combined = [replace(c, score=(c.score + by_name[c.name]) / 2, calibration=None) for c in didv]
    return sorted(combined, key=lambda c: c.score, reverse=True)


def evaluate_channels(matcher, cases, modes=tuple(MODES), progress=None):
    channels = tuple(dict.fromkeys(ch for mode in modes for ch in MODES[mode]))
    labels = {r["name"]: {key: r[key] for key in PARAMETERS} for r in matcher.baseline.index}
    rows = {f"{mode}_{variant}": [] for mode in modes for variant in ("control", "fft")}
    elapsed = dict.fromkeys(rows, 0.)
    seen = set()
    warmup = 0.
    widths = set()
    for case in cases:
        if case.id in seen:
            raise ValueError(f"Duplicate case ID {case.id}")
        if not seen:
            start = perf_counter()
            for channel in channels:
                rank_channel(matcher, case.sample, channel)
            warmup = perf_counter() - start
        seen.add(case.id)
        widths.add(len(case.sample["gate"]))
        ranks = {ch: rank_channel(matcher, case.sample, ch) for ch in channels}
        for key, results in rows.items():
            mode, variant = key.split("_")
            if mode == "both":
                left, t1 = ranks["didv"][variant]
                right, t2 = ranks["current"][variant]
                start = perf_counter()
                ranked = fuse(left, right)
                seconds = t1 + t2 + (perf_counter() - start)
            else:
                ranked, seconds = ranks[mode][variant]
            elapsed[key] += seconds
            results.append(_case_result(case, ranked, labels))
        if progress:
            progress(len(seen))
    if not seen:
        raise ValueError("No benchmark cases supplied")
    reports = {key: _report(results, elapsed[key]) for key, results in rows.items()}
    changes = {}
    for mode in modes:
        pairs = list(zip(rows[f"{mode}_control"], rows[f"{mode}_fft"], strict=True))
        changes[mode] = {
            "changed_winners": sum(a["prediction"] != b["prediction"] for a, b in pairs),
            **{f"{metric}_gains": sum(not a[metric] and b[metric] for a, b in pairs)
               for metric in ("exact", "near")},
            **{f"{metric}_losses": sum(a[metric] and not b[metric] for a, b in pairs)
               for metric in ("exact", "near")},
        }
    return dict(methods=reports, fft_changes=changes, gate_widths=sorted(widths), warmup_seconds=warmup)
