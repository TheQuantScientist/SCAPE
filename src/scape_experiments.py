#!/usr/bin/env python3
"""Reproducible experiments for the SCAPE paper.

The script updates:
  docs/algo2.tex between the GENERATED SCAPE TABLES markers
and also writes:
  docs/scape_tables.tex
  src/scape_experiment_output.txt

It is intentionally dependency-light: NumPy plus the Python standard library.
The default run is sized for a many-core workstation. Use --fast for a quick
smoke run while editing.
"""

from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Callable, Iterable

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SRC = ROOT / "src"


def fmt(x: float, digits: int = 4) -> str:
    if not np.isfinite(x):
        return "--"
    ax = abs(float(x))
    if ax == 0:
        return "$0$"
    if 1.0e-3 <= ax < 1.0e4:
        return f"${x:.{digits}f}$"
    exp = int(math.floor(math.log10(ax)))
    mant = x / (10.0**exp)
    return f"${mant:.{digits}f}{{\\times}}10^{{{exp}}}$"


def soft(v: np.ndarray, t: np.ndarray) -> np.ndarray:
    return np.sign(v) * np.maximum(np.abs(v) - t, 0.0)


def prox_l1_affine(v: np.ndarray, weights: np.ndarray, target: float = 1.0) -> np.ndarray:
    """argmin_a 0.5||a-v||^2 + sum weights_j |a_j| s.t. 1^T a = target."""
    lo = float(np.min(v - weights) - abs(target) - np.sum(np.abs(v)) - 1.0)
    hi = float(np.max(v + weights) + abs(target) + np.sum(np.abs(v)) + 1.0)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        a = soft(v - mid, weights)
        if np.sum(a) > target:
            lo = mid
        else:
            hi = mid
    return soft(v - 0.5 * (lo + hi), weights)


def pdhg_l1_residual(
    A: np.ndarray,
    delta: np.ndarray,
    max_iter: int = 2500,
    tol: float = 1.0e-9,
) -> tuple[np.ndarray, int, float]:
    """Solve min ||A a||_2 + sum delta_j |a_j| subject to 1^T a = 1."""
    p = A.shape[1]
    alpha = np.zeros(p)
    alpha[-1] = 1.0
    alpha_bar = alpha.copy()
    y = np.zeros(A.shape[0])
    norm_A = float(np.linalg.norm(A, 2))
    step = 0.99 / max(norm_A, 1.0e-12)
    tau = step
    sigma = step
    last = alpha.copy()
    for it in range(1, max_iter + 1):
        y += sigma * (A @ alpha_bar)
        yn = float(np.linalg.norm(y))
        if yn > 1.0:
            y /= yn
        old = alpha.copy()
        alpha = prox_l1_affine(alpha - tau * (A.T @ y), tau * delta)
        alpha_bar = alpha + (alpha - old)
        if it % 25 == 0:
            rel = float(np.linalg.norm(alpha - last) / max(1.0, np.linalg.norm(alpha)))
            last = alpha.copy()
            if rel < tol:
                break
    kkt = kkt_residual(A, delta, alpha)
    return alpha, it, kkt


def kkt_residual(A: np.ndarray, delta: np.ndarray, alpha: np.ndarray) -> float:
    r = A @ alpha
    rn = float(np.linalg.norm(r))
    if rn <= 1.0e-14:
        g = np.zeros_like(alpha)
    else:
        g = A.T @ (r / rn)
    # Distance of -g-lambda*1 to the weighted l1 subdifferential.
    lambdas = -g - np.clip(-g, -10.0, 10.0).mean()
    lam = float(np.median(lambdas))
    z = g + lam * np.ones_like(alpha)
    dist = np.zeros_like(alpha)
    active = np.abs(alpha) > 1.0e-8
    dist[active] = z[active] + delta[active] * np.sign(alpha[active])
    dist[~active] = np.maximum(np.abs(z[~active]) - delta[~active], 0.0)
    return float(max(abs(np.sum(alpha) - 1.0), np.linalg.norm(dist, ord=np.inf)))


def rre_coeff(A: np.ndarray, ridge: float = 0.0) -> np.ndarray:
    p = A.shape[1]
    G = A.T @ A + ridge * np.eye(p)
    one = np.ones(p)
    try:
        z = np.linalg.solve(G, one)
    except np.linalg.LinAlgError:
        z = np.linalg.pinv(G) @ one
    denom = float(one @ z)
    if abs(denom) < 1.0e-14:
        a = np.zeros(p)
        a[-1] = 1.0
        return a
    return z / denom


def robust_objective(A: np.ndarray, alpha: np.ndarray, delta: np.ndarray) -> float:
    return float(np.linalg.norm(A @ alpha) + np.sum(delta * np.abs(alpha)))


def robust_objective_gram(G: np.ndarray, alpha: np.ndarray, delta: np.ndarray) -> float:
    q = float(alpha @ G @ alpha)
    return math.sqrt(max(q, 0.0)) + float(np.sum(delta * np.abs(alpha)))


def rre_coeff_gram(G: np.ndarray, ridge: float = 0.0) -> np.ndarray:
    p = G.shape[0]
    H = G + ridge * np.eye(p)
    one = np.ones(p)
    try:
        z = np.linalg.solve(H, one)
    except np.linalg.LinAlgError:
        z = np.linalg.pinv(H, rcond=1.0e-12) @ one
    denom = float(one @ z)
    if abs(denom) < 1.0e-14:
        a = np.zeros(p)
        a[-1] = 1.0
        return a
    return z / denom


def kkt_residual_gram(G: np.ndarray, delta: np.ndarray, alpha: np.ndarray) -> float:
    q = float(alpha @ G @ alpha)
    if q <= 1.0e-28:
        g = np.zeros_like(alpha)
    else:
        g = (G @ alpha) / math.sqrt(max(q, 0.0))
    active = np.abs(alpha) > 1.0e-8
    if np.any(active):
        lam = float(np.median(-g[active] - delta[active] * np.sign(alpha[active])))
    else:
        lam = float(np.median(-g))
    z = g + lam * np.ones_like(alpha)
    dist = np.zeros_like(alpha)
    dist[active] = z[active] + delta[active] * np.sign(alpha[active])
    dist[~active] = np.maximum(np.abs(z[~active]) - delta[~active], 0.0)
    return float(max(abs(np.sum(alpha) - 1.0), np.linalg.norm(dist, ord=np.inf)))


def _add_candidate(best: tuple[float, np.ndarray] | None, G: np.ndarray, delta: np.ndarray,
                   alpha: np.ndarray, tol: float = 5.0e-7) -> tuple[float, np.ndarray] | None:
    if not np.all(np.isfinite(alpha)):
        return best
    if abs(float(np.sum(alpha)) - 1.0) > 1.0e-6:
        return best
    obj = robust_objective_gram(G, alpha, delta)
    if best is None or obj < best[0] - tol:
        return obj, alpha.copy()
    return best


def exact_l1_residual_gram(
    G: np.ndarray,
    delta: np.ndarray,
    baselines: Iterable[np.ndarray] | None = None,
    max_enum_p: int = 12,
) -> tuple[np.ndarray, int, float]:
    """Exact orthant/support enumeration for min sqrt(a^T G a)+delta^T|a|, 1^T a=1.

    For a fixed support and sign pattern, the interior KKT equations reduce to a
    scalar quadratic in the affine multiplier. Enumerating supports therefore
    gives a reliable small-memory solver without SciPy/CVX dependencies.
    """
    G = 0.5 * (G + G.T)
    p = G.shape[0]
    eye = np.eye(p)
    jitter = max(1.0e-13 * float(np.trace(G)) / max(p, 1), 1.0e-15)
    Greg = G + jitter * eye
    best: tuple[float, np.ndarray] | None = None
    count = 0

    base = [] if baselines is None else list(baselines)
    for j in range(p):
        e = np.zeros(p)
        e[j] = 1.0
        base.append(e)
    base.append(np.ones(p) / p)
    base.append(rre_coeff_gram(Greg, ridge=0.0))
    base.append(rre_coeff_gram(Greg, ridge=max(jitter, 1.0e-10 * float(np.trace(Greg)) / max(p, 1))))
    for cand in base:
        best = _add_candidate(best, G, delta, cand)

    if p > max_enum_p:
        # If G = C C^T, then ||A alpha|| = sqrt(alpha^T G alpha)
        # is obtained with A = C^T.
        a, it, _ = pdhg_l1_residual(np.linalg.cholesky(Greg).T, delta, max_iter=5000, tol=1.0e-10)
        best = _add_candidate(best, G, delta, a)
        assert best is not None
        return best[1], it, kkt_residual_gram(G, delta, best[1])

    for mask in range(1, 1 << p):
        idx = np.array([j for j in range(p) if (mask >> j) & 1], dtype=int)
        m = len(idx)
        GJ = Greg[np.ix_(idx, idx)]
        H = np.linalg.pinv(GJ, rcond=1.0e-12)
        one = np.ones(m)
        Acoef = float(one @ H @ one)
        if Acoef <= 1.0e-18:
            continue
        for bits in range(1 << m):
            sig = np.array([1.0 if (bits >> t) & 1 else -1.0 for t in range(m)])
            c = delta[idx] * sig
            Bcoef = 2.0 * float(one @ H @ c)
            Ccoef = float(c @ H @ c) - 1.0
            disc = Bcoef * Bcoef - 4.0 * Acoef * Ccoef
            if disc < -1.0e-12:
                continue
            disc = max(disc, 0.0)
            roots = [(-Bcoef - math.sqrt(disc)) / (2.0 * Acoef),
                     (-Bcoef + math.sqrt(disc)) / (2.0 * Acoef)]
            for lam in roots:
                d = c + lam * one
                denom = float(one @ H @ d)
                if denom >= -1.0e-12:
                    continue
                t = -1.0 / denom
                aJ = -t * (H @ d)
                if np.any(sig * aJ < -2.0e-7):
                    continue
                alpha = np.zeros(p)
                alpha[idx] = aJ
                alpha[np.abs(alpha) < 1.0e-12] = 0.0
                count += 1
                best = _add_candidate(best, G, delta, alpha)
    if best is None:
        alpha = np.zeros(p)
        alpha[-1] = 1.0
        best = (robust_objective_gram(G, alpha, delta), alpha)
    return best[1], count, kkt_residual_gram(G, delta, best[1])


def gaussian_sketch_matrix_from_gram(G: np.ndarray, s: int, rng: np.random.Generator) -> np.ndarray:
    G = 0.5 * (G + G.T)
    jitter = max(1.0e-13 * float(np.trace(G)) / max(G.shape[0], 1), 1.0e-15)
    C = np.linalg.cholesky(G + jitter * np.eye(G.shape[0]))
    return (rng.normal(size=(s, G.shape[0])) @ C.T) / math.sqrt(s)


def countsketch_product(R: np.ndarray, s: int, rng: np.random.Generator) -> np.ndarray:
    n, p = R.shape
    bucket = rng.integers(0, s, size=n)
    sign = rng.choice(np.array([-1.0, 1.0]), size=n)
    Y = np.zeros((s, p), dtype=float)
    np.add.at(Y, bucket, R * sign[:, None])
    return Y


def gaussian_sketch_norm(norm_v: float, a: int, rng: np.random.Generator) -> float:
    z = rng.normal(0.0, norm_v / math.sqrt(a), size=a)
    return float(np.linalg.norm(z))


def chi_square_q(df: int, prob: float) -> float:
    z = NormalDist().inv_cdf(prob)
    val = df * (1.0 - 2.0 / (9.0 * df) + z * math.sqrt(2.0 / (9.0 * df))) ** 3
    return max(val / df, 1.0e-12)


def close_spectrum_window(n: int, p: int, h: float) -> np.ndarray:
    idx = np.arange(n, dtype=float)
    lam = 1.0 - h * idx / max(1.0, n - 1.0)
    cols = []
    for j in range(p):
        cols.append((lam - 1.0) * (lam**j))
    return np.column_stack(cols)


def close_spectrum_rows(indices: np.ndarray, n: int, p: int, h: float) -> np.ndarray:
    idx = indices.astype(float, copy=False)
    lam = 1.0 - h * idx / max(1.0, n - 1.0)
    powers = lam[:, None] ** np.arange(p, dtype=float)[None, :]
    return (lam[:, None] - 1.0) * powers


def close_spectrum_row_norm2(n: int, p: int, h: float) -> np.ndarray:
    idx = np.arange(n, dtype=float)
    lam = 1.0 - h * idx / max(1.0, n - 1.0)
    lam2 = lam * lam
    series = np.zeros_like(lam)
    term = np.ones_like(lam)
    for _ in range(p):
        series += term
        term *= lam2
    return (lam - 1.0) ** 2 * series


def close_spectrum_gram_stream(n: int, p: int, h: float, chunk: int = 250_000) -> np.ndarray:
    G = np.zeros((p, p), dtype=float)
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        rows = close_spectrum_rows(np.arange(start, stop), n, p, h)
        G += rows.T @ rows
    return 0.5 * (G + G.T)


def importance_sampled_close_spectrum_gram(
    n: int,
    p: int,
    h: float,
    samples: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """Unbiased Gram estimate from norm-weighted row samples.

    The residual matrix is never materialized. The returned effective sample
    ratio is useful for reporting how much of the row space the sketch touched.
    """
    weights = close_spectrum_row_norm2(n, p, h)
    total = float(np.sum(weights))
    if total <= 0.0:
        return np.zeros((p, p), dtype=float), 0.0
    cdf = np.cumsum(weights)
    idx = np.searchsorted(cdf, rng.random(samples) * total, side="right")
    idx = np.minimum(idx, n - 1)
    rows = close_spectrum_rows(idx, n, p, h)
    probs_idx = np.maximum(weights[idx] / total, 1.0e-300)
    scale = 1.0 / np.sqrt(samples * probs_idx)
    Z = rows * scale[:, None]
    Gs = Z.T @ Z
    return 0.5 * (Gs + Gs.T), samples / float(n)


def inexact_noise(n: int, p: int, scale: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    raw = rng.normal(size=(n, p))
    raw_norm = np.linalg.norm(raw, axis=0)
    raw /= np.maximum(raw_norm, 1.0e-15)
    radii = scale * (0.35 + 1.30 * np.linspace(0.0, 1.0, p))
    return raw * radii[None, :], radii


@dataclass
class MethodResult:
    method: str
    value: float
    alpha_l1: float
    amp: float
    iters: int
    kkt: float
    seconds: float
    alpha: np.ndarray


@dataclass
class IterSolveResult:
    method: str
    iterations: int
    full_evals: int
    proposed: int
    cert_accepts: int
    explicit_checks: int
    fallbacks: int
    rows_accessed: int
    final_residual: float
    cert_rate: float
    fallback_rate: float
    seconds: float
    trace: list[float]


def solve_methods(R: np.ndarray, delta: np.ndarray, sketch_dim: int, rng: np.random.Generator) -> list[MethodResult]:
    out: list[MethodResult] = []

    t0 = time.perf_counter()
    G = R.T @ R
    gram_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    a_rre = rre_coeff_gram(G)
    rre_time = gram_time + (time.perf_counter() - t0)
    out.append(MethodResult("RRE", robust_objective_gram(G, a_rre, delta), float(np.sum(np.abs(a_rre))),
                            float(np.sum(delta * np.abs(a_rre))), 0, 0.0, rre_time, a_rre))

    t0 = time.perf_counter()
    a_full, enum_full, kkt_full = exact_l1_residual_gram(G, delta, baselines=[a_rre])
    full_time = gram_time + (time.perf_counter() - t0)
    out.append(MethodResult("Full robust", robust_objective_gram(G, a_full, delta), float(np.sum(np.abs(a_full))),
                            float(np.sum(delta * np.abs(a_full))), enum_full, kkt_full, full_time, a_full))

    t0 = time.perf_counter()
    SR = countsketch_product(R, sketch_dim, rng)
    Gs = SR.T @ SR
    a_rre_s = rre_coeff_gram(Gs)
    a_scape, enum_scape, kkt_scape = exact_l1_residual_gram(Gs, delta, baselines=[a_rre_s])
    scape_time = time.perf_counter() - t0
    out.append(MethodResult("SCAPE", robust_objective_gram(G, a_scape, delta), float(np.sum(np.abs(a_scape))),
                            float(np.sum(delta * np.abs(a_scape))), enum_scape, kkt_scape, scape_time, a_scape))
    return out


def experiment_audit_coverage(args: argparse.Namespace, rng: np.random.Generator) -> tuple[str, list[str]]:
    trials = args.audit_trials if not args.fast else min(args.audit_trials, 200)
    dims = [32, 64, 128, 256] if not args.fast else [32, 64]
    gamma = 0.05
    norm_v = 3.0
    rows = []
    raw = ["AuditCoverage"]
    for a in dims:
        qlo = chi_square_q(a, gamma / 2.0)
        qhi = chi_square_q(a, 1.0 - gamma / 2.0)
        ok_upper = 0
        ok_two = 0
        widths = []
        for _ in range(trials):
            sv = gaussian_sketch_norm(norm_v, a, rng)
            upper = sv / math.sqrt(qlo)
            lower = sv / math.sqrt(qhi)
            ok_upper += int(norm_v <= upper)
            ok_two += int(lower <= norm_v <= upper)
            widths.append(upper - lower)
        upper_cov = ok_upper / trials
        two_cov = ok_two / trials
        mean_width = float(np.mean(widths))
        rows.append((a, upper_cov, two_cov, mean_width))
        raw.append(f"{a} {upper_cov:.4f} {two_cov:.4f} {mean_width:.6g}")
    latex = [
        r"\begin{table}[!htbp]",
        r"\caption{Audit-sketch coverage for a fixed residual vector. Gaussian audit sketches use Wilson--Hilferty chi-square quantiles at nominal 95\% coverage.}",
        r"\label{tab:audit-coverage}",
        r"\centering",
        r"\small",
        r"\begin{tabular}{r r r r}",
        r"\toprule",
        r"Audit dim. & Upper coverage & Two-sided coverage & Mean interval width \\",
        r"\midrule",
    ]
    for a, upper_cov, two_cov, mean_width in rows:
        latex.append(f"${a}$ & ${upper_cov:.3f}$ & ${two_cov:.3f}$ & {fmt(mean_width)} \\\\")
    latex += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(latex), raw


def experiment_selection_audit_bias(args: argparse.Namespace, rng: np.random.Generator) -> tuple[str, list[str]]:
    n = 200_000 if not args.fast else 40_000
    p = 8
    trials = args.selection_trials if not args.fast else min(args.selection_trials, 40)
    R0 = close_spectrum_window(n, p, h=0.035)
    noise, delta = inexact_noise(n, p, 1.0e-5, rng)
    R = R0 + noise
    G = R.T @ R
    a_rre = rre_coeff_gram(G)
    dims = [32, 64, 128, 256] if not args.fast else [32, 128]
    rows = []
    raw = ["SelectionAuditBias"]
    for s in dims:
        qlo = chi_square_q(s, 0.025)
        same_ok = 0
        indep_ok = 0
        same_ratio = []
        indep_ratio = []
        l1_vals = []
        for _ in range(trials):
            SR = gaussian_sketch_matrix_from_gram(G, s, rng)
            Gs = SR.T @ SR
            a_rre_s = rre_coeff_gram(Gs)
            a, _enum_count, _kkt = exact_l1_residual_gram(Gs, delta, baselines=[a_rre_s])
            true_norm = math.sqrt(max(float(a @ G @ a), 0.0))
            same_norm = math.sqrt(max(float(a @ Gs @ a), 0.0))
            indep_norm = gaussian_sketch_norm(true_norm, s, rng)
            same_ok += int(true_norm <= same_norm / math.sqrt(qlo))
            indep_ok += int(true_norm <= indep_norm / math.sqrt(qlo))
            same_ratio.append(same_norm / max(true_norm, 1.0e-15))
            indep_ratio.append(indep_norm / max(true_norm, 1.0e-15))
            l1_vals.append(float(np.sum(np.abs(a))))
        rows.append((s, same_ok / trials, indep_ok / trials, float(np.mean(same_ratio)), float(np.mean(indep_ratio)), float(np.mean(l1_vals))))
        raw.append(f"{s} {same_ok/trials:.4f} {indep_ok/trials:.4f} {np.mean(same_ratio):.6g} {np.mean(indep_ratio):.6g} {np.mean(l1_vals):.6g}")
    latex = [
        r"\begin{table}[!htbp]",
        rf"\caption{{Post-selection audit bias over {trials} trials on a close-spectrum window with $n={n}$ and memory $p={p}$. Same-sketch coverage reuses the selection sketch; independent coverage uses a fresh audit sketch.}}",
        r"\label{tab:selection-audit-bias}",
        r"\centering",
        r"\scriptsize",
        r"\begin{tabular}{r r r r r r}",
        r"\toprule",
        "Sketch dim. & Same-sketch cov. & Independent cov. & Same ratio & Indep. ratio & Mean $\\|\\alpha\\|_1$ \\\\",
        r"\midrule",
    ]
    for s, same_cov, indep_cov, same_r, indep_r, l1 in rows:
        latex.append(f"${s}$ & ${same_cov:.3f}$ & ${indep_cov:.3f}$ & {fmt(same_r)} & {fmt(indep_r)} & {fmt(l1)} \\\\")
    latex += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(latex), raw


def experiment_sketch_dimension(args: argparse.Namespace, rng: np.random.Generator) -> tuple[str, list[str]]:
    n = 200_000 if not args.fast else 30_000
    p = 8
    R0 = close_spectrum_window(n, p, h=0.035)
    noise, delta = inexact_noise(n, p, 1.0e-5, rng)
    R = R0 + noise
    G = R.T @ R
    a_rre = rre_coeff_gram(G)
    full_alpha, enum_full, kkt_full = exact_l1_residual_gram(G, delta, baselines=[a_rre])
    full_obj = robust_objective_gram(G, full_alpha, delta)
    dims = [32, 64, 128, 256, 512] if not args.fast else [32, 128]
    rows = []
    raw = ["SketchDimension", f"FullSpace {full_obj:.8g} {np.sum(np.abs(full_alpha)):.8g} {np.sum(delta*np.abs(full_alpha)):.8g} {enum_full} {kkt_full:.3e}"]
    for s in dims:
        t0 = time.perf_counter()
        SR = countsketch_product(R, s, rng)
        Gs = SR.T @ SR
        a_rre_s = rre_coeff_gram(Gs)
        a, enum_count, kkt = exact_l1_residual_gram(Gs, delta, baselines=[a_rre_s])
        sec = time.perf_counter() - t0
        obj = robust_objective_gram(G, a, delta)
        ratio = obj / max(full_obj, 1.0e-15)
        rows.append((s, ratio, float(np.sum(np.abs(a))), float(np.sum(delta * np.abs(a))), enum_count, kkt, sec))
        raw.append(f"{s} {ratio:.6g} {np.sum(np.abs(a)):.6g} {np.sum(delta*np.abs(a)):.6g} {enum_count} {kkt:.3e} {sec:.4f}")
    latex = [
        r"\begin{table}[!htbp]",
        rf"\caption{{Sketch-dimension sensitivity on a close-spectrum window with $n={n}$ and memory $p={p}$. Objective ratio is measured against the full-space robust Gram reference.}}",
        r"\label{tab:sketch-dimension}",
        r"\centering",
        r"\scriptsize",
        r"\begin{tabular}{r r r r r r}",
        r"\toprule",
        "Sketch dim. & Objective ratio & $\\|\\alpha\\|_1$ & Amp. & KKT & Time \\\\",
        r"\midrule",
    ]
    for s, ratio, l1, amp, _enum_count, kkt, sec in rows:
        latex.append(f"${s}$ & {fmt(ratio)} & {fmt(l1)} & {fmt(amp)} & {fmt(kkt)} & {fmt(sec)} \\\\")
    latex += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(latex), raw


def experiment_large_scale(args: argparse.Namespace, rng: np.random.Generator) -> tuple[str, list[str]]:
    sizes = [200_000, 2_000_000, 10_000_000] if not args.fast else [40_000, 200_000]
    p = 10
    h = 0.035
    samples = 4096 if not args.fast else 512
    audit_rows = 1024 if not args.fast else 256
    delta = 2.0e-6 * (0.4 + 1.4 * np.linspace(0.0, 1.0, p))
    rows = []
    raw = ["MatrixFreeLargeScale"]
    for n in sizes:
        t0 = time.perf_counter()
        G = close_spectrum_gram_stream(n, p, h)
        gram_time = time.perf_counter() - t0
        a_rre = rre_coeff_gram(G)

        t0 = time.perf_counter()
        a_full, enum_full, kkt_full = exact_l1_residual_gram(G, delta, baselines=[a_rre])
        full_solve_time = time.perf_counter() - t0
        full_obj = robust_objective_gram(G, a_full, delta)
        rows.append((n, "Full robust", n, 0, n, 1.0, full_obj, 1.0, float(np.sum(np.abs(a_full))),
                     float(np.sum(delta * np.abs(a_full))), enum_full, kkt_full, gram_time + full_solve_time))
        raw.append(f"{n} FullRobust select={n} audit=0 total={n} frac=1.0 obj={full_obj:.8g} ratio=1.0 l1={np.sum(np.abs(a_full)):.8g} amp={np.sum(delta*np.abs(a_full)):.8g} enum={enum_full} kkt={kkt_full:.3e} time={gram_time + full_solve_time:.4f}")

        t0 = time.perf_counter()
        Gs, touched = importance_sampled_close_spectrum_gram(n, p, h, samples, rng)
        a_rre_s = rre_coeff_gram(Gs)
        a_scape, enum_scape, kkt_scape = exact_l1_residual_gram(Gs, delta, baselines=[a_rre_s])
        scape_time = time.perf_counter() - t0
        scape_obj = robust_objective_gram(G, a_scape, delta)
        total_rows = samples + audit_rows
        rows.append((n, "SCAPE sampled", samples, audit_rows, total_rows, total_rows / float(n), scape_obj, scape_obj / max(full_obj, 1.0e-15),
                     float(np.sum(np.abs(a_scape))), float(np.sum(delta * np.abs(a_scape))),
                     enum_scape, kkt_scape, scape_time))
        raw.append(f"{n} SCAPESampled select={samples} audit={audit_rows} total={total_rows} frac={total_rows/float(n):.8g} obj={scape_obj:.8g} ratio={scape_obj/max(full_obj,1e-15):.8g} l1={np.sum(np.abs(a_scape)):.8g} amp={np.sum(delta*np.abs(a_scape)):.8g} enum={enum_scape} kkt={kkt_scape:.3e} time={scape_time:.4f}")
    latex = [
        r"\begin{table}[!htbp]",
        rf"\caption{{Matrix-free large-scale close-spectrum windows with memory $p={p}$. SCAPE uses {samples} norm-weighted rows for selection and {audit_rows} independent rows for audit accounting; objective ratios are evaluated against the full robust Gram reference only for benchmarking.}}",
        r"\label{tab:large-scale}",
        r"\centering",
        r"\scriptsize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{r l r r r r r r r r}",
        r"\toprule",
        r"$n$ & Method & $N_{\rm sel}$ & $N_{\rm aud}$ & $N_{\rm tot}/n$ & Objective & Obj. ratio & $\|\alpha\|_1$ & Amp. & Time \\",
        r"\midrule",
    ]
    for n, method, n_sel, n_aud, _n_total, frac, obj, ratio, l1, amp, _iters, _kkt, sec in rows:
        latex.append(f"${n}$ & {method} & ${n_sel}$ & ${n_aud}$ & {fmt(frac)} & {fmt(obj)} & {fmt(ratio)} & {fmt(l1)} & {fmt(amp)} & {fmt(sec)} \\\\")
    latex += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    return "\n".join(latex), raw


def experiment_columnwise_uncertainty(args: argparse.Namespace, rng: np.random.Generator) -> tuple[str, list[str]]:
    n = 150_000 if not args.fast else 30_000
    p = 8
    R_true = close_spectrum_window(n, p, h=0.032)
    G_true = R_true.T @ R_true
    noise, radii = inexact_noise(n, p, 3.0e-5, rng)
    R_obs = R_true + noise
    G_obs = R_obs.T @ R_obs
    a_rre = rre_coeff_gram(G_obs)
    configs = [
        ("No weights", np.zeros(p)),
        ("Scalar mean", np.full(p, float(np.mean(radii)))),
        ("Scalar max", np.full(p, float(np.max(radii)))),
        ("Columnwise", radii.copy()),
    ]
    rows = []
    raw = ["ColumnwiseUncertainty"]
    for name, delta_fit in configs:
        if np.all(delta_fit == 0.0):
            alpha = a_rre
            enum_count = 0
            kkt = 0.0
        else:
            alpha, enum_count, kkt = exact_l1_residual_gram(G_obs, delta_fit, baselines=[a_rre])
        true_res = math.sqrt(max(float(alpha @ G_true @ alpha), 0.0))
        obs_res = math.sqrt(max(float(alpha @ G_obs @ alpha), 0.0))
        true_amp = float(np.sum(radii * np.abs(alpha)))
        true_obj = true_res + true_amp
        rows.append((name, true_obj, true_res, obs_res, float(np.sum(np.abs(alpha))), true_amp, enum_count, kkt))
        raw.append(f"{name.replace(' ', '')} {true_obj:.8g} {true_res:.8g} {obs_res:.8g} {np.sum(np.abs(alpha)):.8g} {true_amp:.8g} {enum_count} {kkt:.3e}")
    latex = [
        r"\begin{table}[!htbp]",
        rf"\caption{{Columnwise uncertainty ablation on a heterogeneous inexact close-spectrum window with $n={n}$ and memory $p={p}$. All rows are evaluated with the true heterogeneous radii, so lower true robust objective is better.}}",
        r"\label{tab:columnwise-uncertainty}",
        r"\centering",
        r"\scriptsize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l r r r r r r}",
        r"\toprule",
        r"Fit model & True robust obj. & True residual & Observed residual & $\|\alpha\|_1$ & True amp. & KKT \\",
        r"\midrule",
    ]
    for name, true_obj, true_res, obs_res, l1, amp, _enum_count, kkt in rows:
        latex.append(f"{name} & {fmt(true_obj)} & {fmt(true_res)} & {fmt(obs_res)} & {fmt(l1)} & {fmt(amp)} & {fmt(kkt)} \\\\")
    latex += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    return "\n".join(latex), raw


def experiment_tolerance_sweep(args: argparse.Namespace, rng: np.random.Generator) -> tuple[str, list[str]]:
    n = 80_000 if not args.fast else 20_000
    p = 8
    trials = 10 if not args.fast else 3
    eps_values = [1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6]
    R_true = close_spectrum_window(n, p, h=0.030)
    G_true = R_true.T @ R_true
    rows = []
    raw = ["ToleranceSweep"]
    for eps in eps_values:
        vals = []
        amps = []
        for _ in range(trials):
            noise, radii = inexact_noise(n, p, eps, rng)
            R_obs = R_true + noise
            G_obs = R_obs.T @ R_obs
            a_rre = rre_coeff_gram(G_obs)
            ridge = max(1.0e-14, eps * eps)
            a_ridge = rre_coeff_gram(G_obs, ridge=ridge)
            a_cal, _enum_count, _kkt = exact_l1_residual_gram(G_obs, radii, baselines=[a_rre, a_ridge])
            candidates = [a_rre, a_ridge, a_cal]
            vals.append([math.sqrt(max(float(a @ G_true @ a), 0.0)) for a in candidates])
            amps.append([float(np.sum(radii * np.abs(a))) for a in candidates])
        val_mean = np.mean(np.array(vals), axis=0)
        amp_mean = np.mean(np.array(amps), axis=0)
        rows.append((eps, *val_mean.tolist(), *amp_mean.tolist()))
        raw.append(f"{eps:.1e} {val_mean[0]:.8g} {val_mean[1]:.8g} {val_mean[2]:.8g} {amp_mean[0]:.8g} {amp_mean[1]:.8g} {amp_mean[2]:.8g}")
    latex = [
        r"\begin{table}[!htbp]",
        rf"\caption{{Inexact-residual tolerance sweep over {trials} random windows with $n={n}$ and memory $p={p}$. The table reports exact true residuals after selecting coefficients from noisy observed windows.}}",
        r"\label{tab:tolerance-sweep}",
        r"\centering",
        r"\scriptsize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{r r r r r r r}",
        r"\toprule",
        r"$\epsilon$ & RRE residual & Ridge residual & Calibrated residual & RRE amp. & Ridge amp. & Calibrated amp. \\",
        r"\midrule",
    ]
    for eps, rre_res, ridge_res, cal_res, rre_amp, ridge_amp, cal_amp in rows:
        latex.append(f"${eps:.0e}$ & {fmt(rre_res)} & {fmt(ridge_res)} & {fmt(cal_res)} & {fmt(rre_amp)} & {fmt(ridge_amp)} & {fmt(cal_amp)} \\\\")
    latex += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    return "\n".join(latex), raw


def experiment_memory_sweep(args: argparse.Namespace, rng: np.random.Generator) -> tuple[str, list[str]]:
    n = 300_000 if not args.fast else 60_000
    ps = [3, 5, 8, 12, 20, 30] if not args.fast else [3, 8, 20]
    h = 0.034
    base_samples = 4096 if not args.fast else 512
    rows = []
    raw = ["MemorySweep"]
    for p in ps:
        delta = 2.0e-6 * (0.4 + 1.4 * np.linspace(0.0, 1.0, p))
        t0 = time.perf_counter()
        G = close_spectrum_gram_stream(n, p, h)
        gram_time = time.perf_counter() - t0
        a_rre = rre_coeff_gram(G)
        t0 = time.perf_counter()
        a_full, _enum_full, kkt_full = exact_l1_residual_gram(G, delta, baselines=[a_rre], max_enum_p=12)
        full_time = gram_time + (time.perf_counter() - t0)
        full_obj = robust_objective_gram(G, a_full, delta)

        samples = max(base_samples, 12 * p * p)
        t0 = time.perf_counter()
        Gs, touched = importance_sampled_close_spectrum_gram(n, p, h, samples, rng)
        a_rre_s = rre_coeff_gram(Gs)
        a_scape, _enum_scape, kkt_scape = exact_l1_residual_gram(Gs, delta, baselines=[a_rre_s], max_enum_p=12)
        scape_time = time.perf_counter() - t0
        scape_obj = robust_objective_gram(G, a_scape, delta)
        rows.append((p, samples, touched, full_obj, scape_obj / max(full_obj, 1.0e-15),
                     float(np.sum(np.abs(a_scape))), float(np.sum(delta * np.abs(a_scape))),
                     kkt_full, kkt_scape, full_time, scape_time))
        raw.append(f"{p} {samples} {touched:.8g} {full_obj:.8g} {scape_obj/max(full_obj,1e-15):.8g} {np.sum(np.abs(a_scape)):.8g} {np.sum(delta*np.abs(a_scape)):.8g} {kkt_full:.3e} {kkt_scape:.3e} {full_time:.4f} {scape_time:.4f}")
    latex = [
        r"\begin{table}[!htbp]",
        rf"\caption{{Memory-size sensitivity on matrix-free close-spectrum windows with $n={n}$. SCAPE uses norm-weighted row sketches; objective ratios are measured against the full robust Gram reference.}}",
        r"\label{tab:memory-sweep}",
        r"\centering",
        r"\scriptsize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{r r r r r r r r}",
        r"\toprule",
        r"Memory $p$ & Samples & Obj. ratio & $\|\alpha\|_1$ & Amp. & Full time & SCAPE time & SCAPE KKT \\",
        r"\midrule",
    ]
    for p, samples, _touched, _full_obj, ratio, l1, amp, _kkt_full, kkt_scape, full_time, scape_time in rows:
        latex.append(f"${p}$ & ${samples}$ & {fmt(ratio)} & {fmt(l1)} & {fmt(amp)} & {fmt(full_time)} & {fmt(scape_time)} & {fmt(kkt_scape)} \\\\")
    latex += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    return "\n".join(latex), raw


def stencil_map(u: np.ndarray, lam: float, omega: float) -> np.ndarray:
    up = np.roll(u, 1, axis=0)
    down = np.roll(u, -1, axis=0)
    left = np.roll(u, 1, axis=1)
    right = np.roll(u, -1, axis=1)
    avg = 0.25 * (up + down + left + right)
    h2 = 1.0 / ((u.shape[0] + 1) ** 2)
    return (1.0 - omega) * u + omega * (avg + 0.25 * h2 * lam * np.exp(np.clip(u, -5.0, 5.0)))


def stencil_residual(u: np.ndarray, lam: float = 2.2, omega: float = 0.75) -> np.ndarray:
    return stencil_map(u, lam=lam, omega=omega) - u


def stencil_lipschitz_bound(vertices: list[np.ndarray], lam: float = 2.2, omega: float = 0.75) -> float:
    """Certified Lipschitz bound for JF on the convex hull of supplied vertices."""
    N = vertices[0].shape[0]
    h2 = 1.0 / ((N + 1) ** 2)
    U = max(float(np.max(v)) for v in vertices)
    return float(omega * 0.25 * h2 * lam * math.exp(min(U, 5.0)))


def nonlinear_defect_from_window(
    X: np.ndarray,
    alpha: np.ndarray,
    lam: float = 2.2,
    omega: float = 0.75,
) -> tuple[float, float]:
    z = np.tensordot(alpha, X, axes=(0, 0))
    M = stencil_lipschitz_bound([z] + [X[j] for j in range(X.shape[0])], lam=lam, omega=omega)
    diffs = X - z[None, :, :]
    sq = np.sum(diffs * diffs, axis=(1, 2))
    D = 0.5 * M * float(np.sum(np.abs(alpha) * sq))
    return D, M


def stencil_window(N: int, p: int, steps: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    u = 0.02 * rng.normal(size=(N, N))
    xs = []
    rs = []
    for k in range(steps):
        g = stencil_map(u, lam=2.2, omega=0.75)
        r = g - u
        xs.append(u.copy())
        rs.append(r.reshape(-1).copy())
        u = g
    return np.array(xs[-p:]), np.column_stack(rs[-p:])


def experiment_stencil(args: argparse.Namespace, rng: np.random.Generator) -> tuple[str, list[str]]:
    N = 256 if not args.fast else 96
    p = 6
    X, R0 = stencil_window(N, p, steps=18, rng=rng)
    noise, delta = inexact_noise(R0.shape[0], p, 5.0e-6, rng)
    R = R0 + noise
    G = R.T @ R
    results = solve_methods(R, delta, 192 if not args.fast else 64, rng)
    audit_dim = 128
    eta = 0.50
    qlo = chi_square_q(audit_dim, 0.025)
    qhi = chi_square_q(audit_dim, 0.975)
    rows = []
    raw = ["Stencil"]
    cur_norm = math.sqrt(max(float(np.eye(p)[-1] @ G @ np.eye(p)[-1]), 0.0))
    for res in results:
        a = res.alpha
        obs = math.sqrt(max(float(a @ G @ a), 0.0))
        aud = gaussian_sketch_norm(obs, audit_dim, rng)
        U = aud / math.sqrt(qlo) + float(np.sum(delta * np.abs(a)))
        D, M = nonlinear_defect_from_window(X, a)
        L = max(0.0, gaussian_sketch_norm(cur_norm, audit_dim, rng) / math.sqrt(qhi) - delta[-1])
        audit_ratio = U / max(L, 1.0e-15)
        cert_ratio = (U + D) / max(L, 1.0e-15)
        rows.append((res.method, obs, res.alpha_l1, res.amp, U, D, L, audit_ratio, cert_ratio, cert_ratio <= eta, M))
        raw.append(f"{res.method} obs={obs:.6g} l1={res.alpha_l1:.6g} amp={res.amp:.6g} U={U:.6g} D={D:.6g} L={L:.6g} audit_ratio={audit_ratio:.6g} cert_ratio={cert_ratio:.6g} accepted={int(cert_ratio <= eta)} M={M:.6g}")
    latex = [
        r"\begin{table}[!htbp]",
        rf"\caption{{Complete nonlinear SCAPE certificate on a stencil fixed-point window with $N={N}$ per side and memory $p={p}$. The audit ratio is $U_k/L_k$; certified nonlinear acceptance uses $(U_k+D_k)/L_k\le\eta$ with $\eta={eta}$.}}",
        r"\label{tab:stencil}",
        r"\centering",
        r"\scriptsize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l r r r r r r r r}",
        r"\toprule",
        r"Method & Obs. res. & $\|\alpha\|_1$ & Amp. & $U_k$ & $D_k$ & $L_k$ & $U_k/L_k$ & $(U_k+D_k)/L_k$ \\",
        r"\midrule",
    ]
    for method, obs, l1, amp, U, D, L, audit_ratio, cert_ratio, accepted, _M in rows:
        label = method + ("$^\\dagger$" if accepted else "")
        latex.append(f"{label} & {fmt(obs)} & {fmt(l1)} & {fmt(amp)} & {fmt(U)} & {fmt(D)} & {fmt(L)} & {fmt(audit_ratio)} & {fmt(cert_ratio)} \\\\")
    latex += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    return "\n".join(latex), raw


def anderson_candidate(X: np.ndarray, Rcols: np.ndarray) -> np.ndarray:
    p = Rcols.shape[1]
    if p < 2:
        return X[-1] + Rcols[:, -1].reshape(X[-1].shape)
    dF = Rcols[:, 1:] - Rcols[:, :-1]
    dX = X[1:].reshape(p - 1, -1).T - X[:-1].reshape(p - 1, -1).T
    f = Rcols[:, -1]
    try:
        gamma, *_ = np.linalg.lstsq(dF, f, rcond=1.0e-12)
    except np.linalg.LinAlgError:
        gamma = np.zeros(p - 1)
    gk = X[-1].reshape(-1) + f
    cand = gk - (dX + dF) @ gamma
    return cand.reshape(X[-1].shape)


def uniform_sampled_gram(Rcols: np.ndarray, samples: int, rng: np.random.Generator) -> np.ndarray:
    n = Rcols.shape[0]
    idx = rng.integers(0, n, size=min(samples, n))
    Z = Rcols[idx, :] * math.sqrt(n / max(len(idx), 1))
    return 0.5 * (Z.T @ Z + Z.T @ Z)


def run_stencil_solver(
    method: str,
    seed: int,
    N: int,
    p: int,
    max_iter: int,
    tol: float,
    eta: float,
    audit_dim: int,
    select_rows: int,
) -> IterSolveResult:
    rng = np.random.default_rng(seed)
    u = 0.02 * rng.normal(size=(N, N))
    r = stencil_residual(u)
    full_evals = 1
    proposed = cert_accepts = explicit_checks = fallbacks = 0
    sample_access = 0
    X_hist: list[np.ndarray] = []
    R_hist: list[np.ndarray] = []
    trace = [float(np.linalg.norm(r))]
    t0 = time.perf_counter()
    n = N * N
    delta_scale = 2.0e-6
    qlo = chi_square_q(audit_dim, 0.025)
    qhi = chi_square_q(audit_dim, 0.975)

    for _it in range(max_iter):
        cur_norm = float(np.linalg.norm(r))
        if cur_norm <= tol:
            break
        X_hist.append(u.copy())
        R_hist.append(r.reshape(-1).copy())
        if len(X_hist) > p:
            X_hist.pop(0)
            R_hist.pop(0)

        accepted = False
        fallback = False
        if method != "Picard" and len(X_hist) >= p:
            X = np.array(X_hist)
            Rcols = np.column_stack(R_hist)
            delta = delta_scale * (0.35 + 1.30 * np.linspace(0.0, 1.0, p))
            proposed += 1

            if method == "Anderson":
                z = anderson_candidate(X, Rcols)
                explicit_checks += 1
                rz = stencil_residual(z)
                full_evals += 1
                if float(np.linalg.norm(rz)) <= eta * cur_norm:
                    u, r = z, rz
                    accepted = True
                else:
                    fallback = True
            else:
                Gwin = Rcols.T @ Rcols
                a_rre = rre_coeff_gram(Gwin)
                if method == "RRE":
                    alpha = a_rre
                elif method == "Full robust":
                    alpha, _enum_count, _kkt = exact_l1_residual_gram(Gwin, delta, baselines=[a_rre])
                elif method == "SCAPE":
                    Gs = uniform_sampled_gram(Rcols, select_rows, rng)
                    sample_access += min(select_rows, n)
                    a_rre_s = rre_coeff_gram(Gs)
                    alpha, _enum_count, _kkt = exact_l1_residual_gram(Gs, delta, baselines=[a_rre_s])
                    z = np.tensordot(alpha, X, axes=(0, 0))
                    obs_pred = math.sqrt(max(float(alpha @ Gwin @ alpha), 0.0))
                    U = gaussian_sketch_norm(obs_pred, audit_dim, rng) / math.sqrt(qlo) + float(np.sum(delta * np.abs(alpha)))
                    L = max(0.0, gaussian_sketch_norm(cur_norm, audit_dim, rng) / math.sqrt(qhi) - delta[-1])
                    D, _M = nonlinear_defect_from_window(X, alpha)
                    sample_access += audit_dim
                    if U + D <= eta * L:
                        cert_accepts += 1
                        u = z
                        r = stencil_residual(u)
                        full_evals += 1
                        accepted = True
                    else:
                        explicit_checks += 1
                        rz = stencil_residual(z)
                        full_evals += 1
                        if float(np.linalg.norm(rz)) <= eta * cur_norm:
                            u, r = z, rz
                            accepted = True
                        else:
                            fallback = True
                else:
                    raise ValueError(method)

                if method in {"RRE", "Full robust"}:
                    z = np.tensordot(alpha, X, axes=(0, 0))
                    explicit_checks += 1
                    rz = stencil_residual(z)
                    full_evals += 1
                    if float(np.linalg.norm(rz)) <= eta * cur_norm:
                        u, r = z, rz
                        accepted = True
                    else:
                        fallback = True

        if method == "Picard" or len(X_hist) < p or fallback:
            if fallback:
                fallbacks += 1
            u = u + r
            r = stencil_residual(u)
            full_evals += 1
        trace.append(float(np.linalg.norm(r)))
        if accepted:
            continue

    elapsed = time.perf_counter() - t0
    rows_accessed = full_evals * n + sample_access
    cert_rate = cert_accepts / proposed if proposed else 0.0
    fallback_rate = fallbacks / max(len(trace) - 1, 1)
    return IterSolveResult(
        method=method,
        iterations=len(trace) - 1,
        full_evals=full_evals,
        proposed=proposed,
        cert_accepts=cert_accepts,
        explicit_checks=explicit_checks,
        fallbacks=fallbacks,
        rows_accessed=rows_accessed,
        final_residual=trace[-1],
        cert_rate=cert_rate,
        fallback_rate=fallback_rate,
        seconds=elapsed,
        trace=trace,
    )


def experiment_end_to_end(args: argparse.Namespace, rng: np.random.Generator) -> tuple[str, list[str]]:
    N = 128 if not args.fast else 64
    p = 6
    max_iter = 45 if not args.fast else 25
    tol = 5.0e-5 if not args.fast else 1.0e-4
    eta = 0.80
    audit_dim = 192 if not args.fast else 64
    select_rows = 2048 if not args.fast else 512
    methods = ["Picard", "RRE", "Anderson", "Full robust", "SCAPE"]
    base_seed = int(rng.integers(0, 2**31 - 1))
    rows = [run_stencil_solver(m, base_seed, N, p, max_iter, tol, eta, audit_dim, select_rows) for m in methods]
    raw = ["EndToEndStencil"]
    for r in rows:
        raw.append(f"{r.method} iter={r.iterations} evals={r.full_evals} proposed={r.proposed} cert={r.cert_accepts} explicit={r.explicit_checks} fallback={r.fallbacks} rows={r.rows_accessed} final={r.final_residual:.8g} cert_rate={r.cert_rate:.4f} fallback_rate={r.fallback_rate:.4f} time={r.seconds:.4f}")

    latex = [
        r"\begin{table}[!htbp]",
        rf"\caption{{End-to-end nonlinear stencil fixed-point solve with $N={N}$ per side, memory $p={p}$, $\eta={eta}$, selection rows {select_rows}, and audit dimension {audit_dim}. Full residual evaluations include normal iteration residuals and explicit candidate checks.}}",
        r"\label{tab:end-to-end}",
        r"\centering",
        r"\scriptsize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l r r r r r r r r r}",
        r"\toprule",
        r"Method & Iter. & Full evals & Proposed & Cert. acc. & Explicit & Fallback & Rows accessed & Final res. & Time \\",
        r"\midrule",
    ]
    for r in rows:
        cert = "--" if r.method != "SCAPE" else f"${r.cert_accepts}$"
        latex.append(f"{r.method} & ${r.iterations}$ & ${r.full_evals}$ & ${r.proposed}$ & {cert} & ${r.explicit_checks}$ & ${r.fallbacks}$ & ${r.rows_accessed}$ & {fmt(r.final_residual)} & {fmt(r.seconds)} \\\\")
    latex += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]

    checkpoints = [0, 5, 10, 20, 30, 45]
    latex += [
        r"\begin{table}[!htbp]",
        r"\caption{Residual history for the end-to-end nonlinear stencil solve. Values are residual norms after the listed iteration; missing entries mean the method had already terminated.}",
        r"\label{tab:end-to-end-trace}",
        r"\centering",
        r"\scriptsize",
        r"\begin{tabular}{l r r r r r r}",
        r"\toprule",
        r"Method & $0$ & $5$ & $10$ & $20$ & $30$ & $45$ \\",
        r"\midrule",
    ]
    for r in rows:
        vals = []
        for c in checkpoints:
            vals.append(fmt(r.trace[c]) if c < len(r.trace) else "--")
        latex.append(f"{r.method} & " + " & ".join(vals) + r" \\")
    latex += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(latex), raw


def experiment_gate_sensitivity(args: argparse.Namespace, rng: np.random.Generator) -> tuple[str, list[str]]:
    N = 96 if not args.fast else 48
    p = 6
    max_iter = 30 if not args.fast else 18
    tol = 8.0e-5
    select_rows = 1024 if not args.fast else 256
    audit_dims = [64, 128, 256] if not args.fast else [64, 128]
    etas = [0.60, 0.80, 0.90] if not args.fast else [0.80, 0.90]
    base_seed = int(rng.integers(0, 2**31 - 1))
    rows = []
    raw = ["GateSensitivity"]
    for a in audit_dims:
        for eta in etas:
            r = run_stencil_solver("SCAPE", base_seed, N, p, max_iter, tol, eta, a, select_rows)
            rows.append((a, eta, r.proposed, r.cert_accepts, r.cert_rate, r.fallback_rate, r.full_evals, r.rows_accessed, r.final_residual))
            raw.append(f"a={a} eta={eta:.2f} proposed={r.proposed} cert={r.cert_accepts} cert_rate={r.cert_rate:.4f} fallback_rate={r.fallback_rate:.4f} evals={r.full_evals} rows={r.rows_accessed} final={r.final_residual:.8g}")
    latex = [
        r"\begin{table}[!htbp]",
        rf"\caption{{SCAPE gate sensitivity on an end-to-end stencil solve with $N={N}$ per side and selection rows {select_rows}. Certification rate is certified accepts divided by proposed candidates; fallback rate is fallback steps divided by iterations.}}",
        r"\label{tab:gate-sensitivity}",
        r"\centering",
        r"\scriptsize",
        r"\begin{tabular}{r r r r r r r r}",
        r"\toprule",
        r"Audit dim. & $\eta$ & Proposed & Cert. acc. & Cert. rate & Fallback rate & Full evals & Final res. \\",
        r"\midrule",
    ]
    for a, eta, proposed, cert, cert_rate, fallback_rate, evals, _rows_accessed, final_res in rows:
        latex.append(f"${a}$ & ${eta:.2f}$ & ${proposed}$ & ${cert}$ & {fmt(cert_rate)} & {fmt(fallback_rate)} & ${evals}$ & {fmt(final_res)} \\\\")
    latex += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(latex), raw


def write_outputs(sections: Iterable[tuple[str, list[str]]]) -> None:
    latex_chunks: list[str] = []
    raw_lines: list[str] = []
    for latex, raw in sections:
        latex_chunks.append(latex)
        raw_lines.extend(raw)
        raw_lines.append("")
    tables = "\n".join(latex_chunks).strip() + "\n"
    raw_text = "\n".join(raw_lines)
    (SRC / "scape_experiment_output.txt").write_text(raw_text)

    # Keep the manuscript self-contained for Overleaf: update the marked block
    # inside docs/algo2.tex directly. Also write a fragment for inspection.
    (DOCS / "scape_tables.tex").write_text(tables)
    paper_path = DOCS / "algo2.tex"
    paper = paper_path.read_text()
    begin = "% BEGIN GENERATED SCAPE TABLES"
    end = "% END GENERATED SCAPE TABLES"
    block = begin + "\n" + tables + end
    if begin not in paper or end not in paper:
        raise RuntimeError("Generated table markers not found in docs/algo2.tex")
    i = paper.index(begin)
    j = paper.index(end, i) + len(end)
    paper_path.write_text(paper[:i] + block + paper[j:])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20261005)
    parser.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    parser.add_argument("--audit-trials", type=int, default=5000)
    parser.add_argument("--selection-trials", type=int, default=200)
    parser.add_argument("--fast", action="store_true", help="smaller smoke-test sizes")
    args = parser.parse_args()

    # BLAS/OpenMP libraries read these at import time in many environments, but
    # setting them here still documents the intended full-CPU execution mode.
    os.environ.setdefault("OMP_NUM_THREADS", str(args.workers))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(args.workers))
    os.environ.setdefault("MKL_NUM_THREADS", str(args.workers))

    rng = np.random.default_rng(args.seed)
    jobs = [
        ("audit coverage", experiment_audit_coverage),
        ("selection-audit bias", experiment_selection_audit_bias),
        ("sketch-dimension sweep", experiment_sketch_dimension),
        ("matrix-free large-scale benchmark", experiment_large_scale),
        ("columnwise uncertainty ablation", experiment_columnwise_uncertainty),
        ("inexact tolerance sweep", experiment_tolerance_sweep),
        ("memory-size sweep", experiment_memory_sweep),
        ("nonlinear stencil benchmark", experiment_stencil),
        ("end-to-end stencil solve", experiment_end_to_end),
        ("gate sensitivity sweep", experiment_gate_sensitivity),
    ]
    sections = []
    t_all = time.perf_counter()
    for name, fn in jobs:
        t0 = time.perf_counter()
        print(f"[SCAPE] starting {name}", flush=True)
        sections.append(fn(args, rng))
        print(f"[SCAPE] finished {name} in {time.perf_counter() - t0:.2f}s", flush=True)
    write_outputs(sections)
    print(f"[SCAPE] wrote outputs in {time.perf_counter() - t_all:.2f}s", flush=True)


if __name__ == "__main__":
    main()
