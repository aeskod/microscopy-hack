"""Validated DMFT iteration for the pinned tbg-ipt CPU and FP64 CUDA lattices.

Uses the conventions of external/tbg-ipt/src/dmft_ipt.py (MIT, copyright
2026 Andrey Ustyuzhanin and the tbg-ipt contributors, see external/tbg-ipt/LICENSE).
"""
from dataclasses import dataclass

import numpy as np

import dmft_ipt
import thf


@dataclass
class Residual:
    sig: np.ndarray
    dm: np.ndarray
    scale: float

    @property
    def dsig(self):
        return np.max(np.abs(self.sig)) / self.scale

    @property
    def ddm(self):
        return np.max(np.abs(self.dm))

    def scaled(self, sig_scale, tol_sig, tol_dm):
        # Weight the two RMS norms equally, independent of frequency count.
        return np.concatenate((self.sig.ravel() / (sig_scale * tol_sig * np.sqrt(self.sig.size)),
                               self.dm.ravel() / (tol_dm * np.sqrt(self.dm.size))))


def aitken(previous, current, alpha, bounds, tol_sig, tol_dm):
    """Vector Aitken relaxation using a common metric for the secant pair."""
    low, high = bounds
    scale = max(previous.scale, current.scale)
    r = previous.scaled(scale, tol_sig, tol_dm)
    delta = current.scaled(scale, tol_sig, tol_dm) - r
    denom = np.vdot(delta, delta).real
    if denom <= np.finfo(float).eps * np.vdot(r, r).real:
        return alpha
    estimate = -alpha * np.vdot(r, delta).real / denom
    return float(np.clip(estimate, low, high)) if np.isfinite(estimate) else low


def _initial(nu, w, gamma_c, seed):
    if seed is None:
        return np.full_like(w, -1j * gamma_c, dtype=complex), thf.symmetric_dm(nu)["up"], 0.
    with np.load(seed, allow_pickle=False) as data:
        if "converged" in data and not bool(data["converged"]):
            raise ValueError("Unconverged checkpoint")
        sig, dm, mu = data["sig"], data["dm"], float(data["mu"])
        if not np.array_equal(data["w"], w) or sig.shape != w.shape or dm.shape != (12, 12):
            raise ValueError("Incompatible checkpoint grid or density")
        if not all(np.isfinite(x).all() for x in (sig, dm, mu)):
            raise ValueError("Non-finite checkpoint")
        return sig, dm, mu


def solve(nu, T=11.6, sample_len=6, wmax=300., dw=.25, gamma_c=1., maxit=200,
          tol_sig=5e-3, tol_dm=5e-4, seed=None, eta=None, verbose=True,
          amix=(.03, .15), eta_s=0., *, lattice=dmft_ipt.Lattice):
    """Run deterministic, damped Aitken steps. Each history row measures the updated state."""
    if "vf" in thf.TERMS:
        raise ValueError("Adaptive mixing does not yet include the per-k vf density")
    low, high = amix
    if not 0 < low <= high <= 1 or maxit < 1 or not 0 < tol_sig or not 0 < tol_dm:
        raise ValueError("Invalid mixing bounds, iteration limit or tolerances")
    w = dmft_ipt.grid(wmax, dw)
    beta = 1. / (thf.KB * T)
    eta = dw if eta is None else eta
    lat = lattice(*thf.sample_BZ_direct(sample_len), thf.SBhamiltonian(), w, beta, gamma_c)
    sig, dm, mu = _initial(nu, w, gamma_c, seed)

    def evaluate(s, d, start_mu, full=False):
        nf = float(np.trace(d[8:, 8:]).real / 4)
        field = thf.mean_field_terms({"up": d, "down": d}, "up")
        m, obs = dmft_ipt.find_mu(lat, nu, s, field, nf, start_mu, full_c=full)
        target = obs["nf"]
        s_new, diag = dmft_ipt._ipt_consistent(obs["Gf"], s, m, nf, target, w, beta, eta, eta_s)
        d_new = obs["dm"].copy()
        d_new[8:, 8:] = np.eye(4) * target
        residual = Residual(s_new - s, d_new - d, max(np.max(np.abs(s_new)), 1e-9))
        row = (m, diag["mut"], target, diag["n0"], diag["nn"], diag["a"],
               residual.dsig, residual.ddm, obs["nu"])
        if not np.isfinite(row).all() or not np.isfinite(obs["Gloc"]).all():
            raise FloatingPointError("Non-finite DMFT evaluation")
        return residual, row, obs

    def score(row):
        return max(row[6] / tol_sig, row[7] / tol_dm, abs(row[8] - nu) / 1e-4)

    residual, row, _ = evaluate(sig, dm, mu)
    alpha = (low + high) / 2
    hist, alphas, backtracks = [], [], []
    for it in range(1, maxit + 1):
        retries = 0
        while True:
            trial_sig = sig + alpha * residual.sig
            trial_dm = dm + alpha * residual.dm
            try:
                trial, new_row, obs = evaluate(trial_sig, trial_dm, row[0])
                # Allow modest transient growth. Always retry from the unchanged state.
                if alpha <= low or score(new_row) <= 1.25 * max(1., score(row)):
                    break
            except FloatingPointError:
                if alpha <= low:
                    raise
            alpha = max(low, alpha / 2)
            retries += 1
        sig, dm = trial_sig, trial_dm
        if score(new_row) < 1 or it == maxit:
            # Recompute the full operator at the exact state that would be saved.
            trial, new_row, obs = evaluate(sig, dm, new_row[0], full=True)
        hist.append((it, *new_row))
        alphas.append(alpha)
        backtracks.append(retries)
        if verbose:
            print(f"it {it:3d} alpha {alpha:.5f} dSig {new_row[6]:.2e} "
                  f"dDM {new_row[7]:.2e} nu {new_row[8]:.6f}", flush=True)
        if score(new_row) < 1 or it == maxit:
            break
        alpha = aitken(residual, trial, alpha, amix, tol_sig, tol_dm)
        residual, row = trial, new_row

    return dict(w=w, sig=sig, dm=dm, mu=new_row[0], nf=float(np.trace(dm[8:, 8:]).real / 4),
                nu=obs["nu"], Gloc=obs["Gloc"], Gf=obs["Gf"], eta=eta, eta_s=eta_s,
                terms=np.array(sorted(thf.TERMS), dtype=str), U=thf.U, U2=thf.U2, T=T,
                params_file=thf.PARAMS_FILE, params_json=thf.PARAMS_JSON, theta=thf.THETA,
                W1=thf.W1, W3=thf.W3, V=thf.V, J=thf.J, beta=beta, sample_len=sample_len,
                gamma_c=gamma_c, hist=np.array(hist), converged=bool(score(new_row) < 1),
                mixing="aitken", amix=np.array(amix), alphas=np.array(alphas),
                backtracks=np.array(backtracks), target_nu=nu, tol_sig=tol_sig, tol_dm=tol_dm,
                seed_path=str(seed) if seed is not None else "", lattice=lattice.__name__)
