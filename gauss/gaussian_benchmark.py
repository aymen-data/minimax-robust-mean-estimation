"""Gaussian subspace-ball benchmark for the small-block estimator.

    python gaussian_benchmark.py --output . --repeats 200

Reusing a seed reproduces all statistical columns. Wall-clock timings depend
on the machine and what else is running. Requires NumPy and SciPy.
"""
import argparse
import csv
import json
import math
from pathlib import Path
from platform import platform, python_version
from time import perf_counter

import numpy as np
import scipy
from scipy.optimize import linprog
from scipy.stats import t as student_t


SEED = 241127
N = 101
RADIUS = 3.0
TRUTH = np.array([.8, -.4, .2, -.1])
H = np.array([.55, -.30, .20, .10])
SPECTRA = {
    "flat": np.array([2., 2., 2., 2.]),
    "paired": np.array([3., 3., 1., 1.]),
    "skewed": np.array([4., 3., .75, .25]),
}
ATTACKS = {"axis": np.array([1., 0., 0., 0.]), "diagonal": np.full(4, .5)}
BUDGETS = (0, 20, 45)
METHODS = ("mean", "coordinate", "geometric", "directional")
ANGLE = 2*np.pi*np.arange(16)/16
NET = np.column_stack((np.cos(ANGLE), np.sin(ANGLE)))
LP_A = np.column_stack((np.vstack([NET, -NET]), -np.ones(32)))


def dyadic_subblocks(variance, q=2):
    """Dyadic intervals (L/2, L], splitting ties and preserving eigenbasis order."""
    if q not in (1, 2):
        raise ValueError("This implementation supports block sizes 1 and 2.")
    remaining = np.arange(len(variance))
    level = float(max(variance))
    groups = []
    while remaining.size:
        keep = variance[remaining] > level/2
        idx = remaining[keep]
        groups.extend(idx[i:i+q] for i in range(0, len(idx), q))
        remaining = remaining[~keep]
        level /= 2
    return groups


def reduced_map(variance):
    """Exact known-covariance compression for X=(Y+Wh,W), with W standard normal."""
    sigma = np.block([[np.diag(variance) + np.outer(H, H), H[:, None]],
                      [H[None, :], np.ones((1,1))]])
    basis = np.vstack([np.eye(4), np.zeros((1, 4))])
    precision_basis = np.linalg.solve(sigma, basis)
    L = np.linalg.solve(basis.T @ precision_basis, precision_basis.T)
    np.testing.assert_allclose(L, np.column_stack((np.eye(4), -H)), atol=1e-12)
    np.testing.assert_allclose(L @ sigma @ L.T, np.diag(variance), atol=1e-12)
    return L


def geometric_median(points, tol=1e-10, max_iter=4000):
    """Modified Weiszfeld iteration with the subgradient test at data points."""
    x = np.median(points, axis=0)
    for _ in range(max_iter):
        residual = points - x
        distances = np.linalg.norm(residual, axis=1)
        away = distances > 1e-14
        if not np.any(away):
            return x
        inverse = 1 / distances[away]
        scores = np.sum(residual[away] * inverse[:, None], axis=0)
        size = np.linalg.norm(scores)
        coincident = np.count_nonzero(~away)
        if size <= coincident:
            return x
        dx = (1-coincident/size)*scores/inverse.sum()
        if np.linalg.norm(dx) <= tol*(1+np.linalg.norm(x)):
            return x+dx
        x = x+dx
    raise RuntimeError("Geometric median did not converge.")


def directional_median(points, scale, groups):
    whitened = points/scale
    estimate = np.empty(points.shape[1])
    for idx in groups:
        if idx.size == 1:
            estimate[idx] = np.median(whitened[:, idx])
        else:
            med = np.median(whitened[:, idx] @ NET.T, axis=0)
            res = linprog([0., 0., 1.], A_ub=LP_A, b_ub=np.r_[med, -med],
                          bounds=[(None,None), (None,None), (0,None)], method="highs-ds")
            if not res.success:
                raise RuntimeError(res.message)
            estimate[idx] = res.x[:2]
    return estimate*scale


def fit_estimator(method, points, scale, groups):
    if method == "mean":
        center = points.mean(axis=0)
    elif method == "coordinate":
        center = np.median(points,axis=0)
    elif method == "geometric":
        center = geometric_median(points)
    else:
        center = directional_median(points, scale, groups)
    return center*min(1., RADIUS/max(np.linalg.norm(center), 1e-15))


def write_csv(path, rows):
    with path.open("w",newline="",encoding="utf-8") as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def mean_and_se(values):
    a = np.asarray(values)
    return float(a.mean()),float(a.std(ddof=1)/math.sqrt(len(a)))


def run(out, repeats=200, seed=SEED):
    if repeats < 2:
        raise ValueError("At least two independent samples are required.")
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    rng = np.random.default_rng(seed)
    L = {key: reduced_map(v) for key,v in SPECTRA.items()}
    groups = {key: dyadic_subblocks(v) for key,v in SPECTRA.items()}
    rows = []
    critical = float(student_t.ppf(.975, repeats-1))
    start = perf_counter()
    for rep in range(repeats):
        Z = rng.standard_normal((N,4))
        residual = rng.standard_normal(N)
        for key, var in SPECTRA.items():
            scale = np.sqrt(var)
            y = TRUTH + Z*scale
            x = np.column_stack((y + residual[:,None]*H,residual))
            for attack, direction in ATTACKS.items():
                order = np.argsort(Z @ direction, kind="stable")
                donor = TRUTH + 20*scale*direction
                for budget in BUDGETS:
                    ix = order[:budget]
                    corrupted = x.copy()
                    # Change exactly the selected rows in the ambient experiment,
                    # preserving each residual, so L sends all replacements to donor.
                    corrupted[ix,:4] = donor + residual[ix,None]*H
                    points = corrupted @ L[key].T
                    if rep == 0:
                        np.testing.assert_allclose(points[order[budget:]], y[order[budget:]], atol=1e-12)
                        if budget:
                            np.testing.assert_allclose(points[ix], np.broadcast_to(donor,(budget,4)),atol=1e-12)
                    for method in METHODS:
                        tick = perf_counter()
                        est = fit_estimator(method, points, scale, groups[key])
                        sec = perf_counter()-tick
                        rows.append(dict(spectrum=key, attack=attack, k=budget, replicate=rep,
                                         method=method, squared_error=float(np.sum((est-TRUTH)**2)),
                                         fit_ms=1000*sec))
        if (rep+1) % 50 == 0:
            print(f"Completed {rep+1}/{repeats} paired samples.",flush=True)
    write_csv(out/"gauss_losses.csv",rows)
    index = {(r["spectrum"], r["attack"], r["k"], r["replicate"], r["method"]):r for r in rows}
    assert len(index) == repeats*3*2*3*4
    summary, paired = [], []
    for key in SPECTRA:
        for attack in ATTACKS:
            for k in BUDGETS:
                vectors={}
                for method in METHODS:
                    block = [index[key,attack,k,i,method] for i in range(repeats)]
                    values = np.array([r["squared_error"] for r in block])
                    vectors[method] = values
                    avg,se = mean_and_se(values)
                    times = np.array([r["fit_ms"] for r in block])
                    summary.append(dict(spectrum=key,attack=attack,k=k,method=method,n=repeats,
                                        mean_loss=avg,mcse=se,lo95=avg-critical*se,hi95=avg+critical*se,
                                        median_fit_ms=float(np.median(times)),mean_fit_ms=float(times.mean())))
                for method in METHODS[:-1]:
                    avg,se=mean_and_se(vectors["directional"]-vectors[method])
                    paired.append(dict(spectrum=key,attack=attack,k=k,compared_to=method,
                        directional_minus_comparator=avg,mcse=se,lo95=avg-critical*se,hi95=avg+critical*se))
    write_csv(out/"gauss_summary.csv",summary)
    write_csv(out/"gauss_paired.csv",paired)
    meta=dict(seed=seed,n=N,repeats=repeats,radius=RADIUS,truth=TRUTH.tolist(),h=H.tolist(),
              spectra={k:v.tolist() for k,v in SPECTRA.items()},directions={k:v.tolist() for k,v in ATTACKS.items()},
              budgets=BUDGETS,q=2,net_size_2d=16,replacement_distance_whitened=20,
              groups_zero_based={k:[idx.tolist() for idx in group] for k,group in groups.items()},
              independent_samples=repeats,row_count=len(rows),
              ci="Pointwise Student t Monte Carlo intervals for independent replications; same draws across methods, attacks, spectra and budgets. The two k=0 attack labels duplicate the clean observations.",
              timing="Elapsed fitting and ball projection per method, including program solves; excludes shared sample generation and precision reduction. Timings vary by machine.",
              python=python_version(),numpy=np.__version__,scipy=scipy.__version__,platform=platform(),
              elapsed_seconds=perf_counter()-start)
    (out/"gauss_metadata.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("."))
    parser.add_argument("--repeats",type=int,default=200)
    parser.add_argument("--seed",type=int,default=SEED)
    options=parser.parse_args()
    run(options.output,options.repeats,options.seed)
