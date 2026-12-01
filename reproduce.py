#!/usr/bin/env python3
"""Reproduce the numerical tables and algebraic checks in the manuscript.

Run: python reproduce.py --output results
Dependencies: NumPy and SciPy. No external data or network access is used.
"""
from __future__ import annotations
import argparse
import csv
import json
import platform
from pathlib import Path
import numpy as np
import scipy
from scipy.stats import binom, norm

SEED = 20261107

def psi(n: int, k: int) -> float:
    if n < 1 or k < 0 or 2 * k >= n:
        raise ValueError('Require n >= 1 and 0 <= k < n/2.')
    eps = k / n
    return 1 / n + eps * eps * (1 - np.log1p(-2 * eps))

def worst_median_losses(x: np.ndarray, k: int) -> np.ndarray:
    """Exact pointwise worst squared loss at mean zero under <=k replacements.

    The median is the order statistic with 1-based rank ceil(n/2), including
    for even n. The attack may depend on the clean sample and the estimator.
    """
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError('x must be a finite matrix of replication-by-sample data.')
    n = x.shape[1]
    if k < 0 or 2*k >= n:
        raise ValueError('Invalid replacement budget.')
    m = (n + 1) // 2
    lo, hi = m-k-1, m+k-1
    ordered = np.partition(x, (lo, hi), axis=1)
    return np.maximum(ordered[:, lo] ** 2, ordered[:, hi] ** 2)

def summarize(loss: np.ndarray) -> tuple[float, float]:
    return float(loss.mean()), float(loss.std(ddof=1)/np.sqrt(loss.size))

def save_csv(path: Path, rows: list[dict]) -> None:
    with path.open('w', newline='', encoding='utf-8') as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def run(output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    n, rep1, rep2 = 201, 30000, 15000
    x = rng.standard_normal((rep1, n))
    rows1 = []
    for k in (0, 10, 20, 50, 80, 95, 100):
        mean, se = summarize(worst_median_losses(x, k))
        scale = psi(n, k)
        rows1.append(dict(N=n, k=k, epsilon=k/n, psi=scale,
                          worst_median_risk=mean, mc_standard_error=se,
                          risk_over_psi=mean/scale, replications=rep1))
    del x
    z1, z2 = rng.standard_normal((2, rep2, n))
    rows2 = []
    for lam in (1, 4, 25, 100, 1000):
        x1, x2 = z1, np.sqrt(lam)*z2
        efficient = np.sqrt(2) * (x1+x2/lam)/(1+1/lam)
        naive = (x1+x2)/np.sqrt(2)
        risk_e, se_e = summarize(worst_median_losses(efficient, 20))
        risk_n, se_n = summarize(worst_median_losses(naive, 20))
        tau2, naive_var = 2*lam/(1+lam), (1+lam)/2
        rows2.append(dict(lambda_value=lam, efficient_variance=tau2,
                          naive_variance=naive_var, efficient_risk=risk_e,
                          efficient_mc_se=se_e, naive_risk=risk_n,
                          naive_mc_se=se_n, theoretical_ratio=naive_var/tau2,
                          observed_ratio=risk_n/risk_e, N=n, k=20,
                          replications=rep2))
    # Independent algebraic checks; these checks are NOT mathematical proofs.
    max_cov_error, min_residual_eig = 0.0, 0.0
    for _ in range(100):
        a = rng.standard_normal((7,7))
        sigma = a@a.T + 0.2*np.eye(7)
        b, _ = np.linalg.qr(rng.standard_normal((7,3)))
        precision_b = np.linalg.solve(sigma,b)
        v = np.linalg.inv(b.T@precision_b)
        ell = v@precision_b.T
        residual = sigma-b@v@b.T
        errors = (np.linalg.norm(ell@b-np.eye(3)),
                  np.linalg.norm(ell@sigma@ell.T-v),
                  np.linalg.norm(ell@sigma-v@b.T))
        max_cov_error = max(max_cov_error, *map(float, errors))
        min_residual_eig = min(min_residual_eig,
                               float(np.linalg.eigvalsh(residual).min()))
    min_coupling = 1.0
    for nn in range(3, 501):
        kk = np.arange(1, (nn+1)//2)
        kk = kk[(kk/nn)>3/8]
        if kk.size:
            mm = nn-2*kk
            prob = binom.sf(mm-1, nn, 2*mm/nn)
            min_coupling = min(min_coupling, float(prob.min()))
    u = np.geomspace(1e-12, .25, 10000)
    quantile_ratio = norm.isf(u)**2 / np.log(np.e/u)
    assert max_cov_error < 1e-9
    assert min_residual_eig > -1e-9
    assert min_coupling >= 1/6-1e-12
    assert quantile_ratio.min() >= 1/13-1e-12
    checks = dict(seed=SEED, python=platform.python_version(),
                  numpy=np.__version__, scipy=scipy.__version__,
                  maximum_linear_reduction_identity_error=max_cov_error,
                  minimum_residual_covariance_eigenvalue=min_residual_eig,
                  minimum_near_breakdown_coupling_probability=min_coupling,
                  minimum_tested_quantile_ratio=float(quantile_ratio.min()),
                  scalar_replications=rep1, anisotropic_replications=rep2,
                  note='Numerical checks and illustrations, not proof or novelty certification.')
    save_csv(output/'median_risk.csv',rows1)
    save_csv(output/'anisotropy.csv',rows2)
    (output/'validation.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    with (output/'scalar_rows.tex').open('w') as f:
        for r in rows1:
            f.write(f"{r['k']} & {r['epsilon']:.4f} & {r['psi']:.5f} & "
                    f"{r['worst_median_risk']:.5f} & {r['mc_standard_error']:.5f} & "
                    f"{r['risk_over_psi']:.3f} \\\\\n")
    with (output/'anisotropic_rows.tex').open('w') as f:
        for r in rows2:
            f.write(f"{r['lambda_value']} & {r['efficient_variance']:.3f} & "
                    f"{r['efficient_risk']:.4f} & {r['efficient_mc_se']:.4f} & "
                    f"{r['naive_risk']:.4f} & {r['naive_mc_se']:.4f} & "
                    f"{r['theoretical_ratio']:.3f} & {r['observed_ratio']:.3f} \\\\\n")
    print(json.dumps(checks,indent=2))
    print('\nScalar table:')
    for row in rows1:
        print(row)
    print('\nAnisotropic table:')
    for row in rows2:
        print(row)
    return checks

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results'))
    args = parser.parse_args()
    run(args.output)
