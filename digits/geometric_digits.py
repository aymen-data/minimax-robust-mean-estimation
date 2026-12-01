"""Geometric-median baseline on the unchanged UCI Optdigits experiment.

From the source bundle: python geometric_digits.py --ml-dir ml --output digits
Input accuracy_runs.csv contains counts from the three v2.3 classifiers.
"""
import argparse
from collections import defaultdict
import csv
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import t


def geometric_medians(samples, tol=1e-11, max_iterations=1000):
    """Minimize sum of Euclidean distances for each class, in original PCA units.

    The modified Weiszfeld update also handles a current iterate that coincides
    with one or more input points (Vardi & Zhang, 2000).
    """
    centres = samples.mean(axis=1)
    scale = np.linalg.norm(samples - centres[:, None, :], axis=2).mean(axis=1)
    scale = np.maximum(1., scale)
    for iteration in range(1, max_iterations+1):
        delta = samples - centres[:, None, :]
        distances = np.linalg.norm(delta, axis=2)
        match = distances <= 8*np.finfo(float).eps*scale[:, None]
        inv = np.divide(1., distances, out=np.zeros_like(distances), where=~match)
        weights = inv.sum(axis=1)
        score = (delta * inv[..., None]).sum(axis=1)
        magnitude = np.linalg.norm(score, axis=1)
        # Zero is already a valid subgradient when the coincident multiplicity
        # is at least the norm of the smooth score.
        numerator = np.maximum(magnitude - match.sum(axis=1), 0.)
        coeff = np.divide(numerator, magnitude*weights, out=np.zeros_like(magnitude),
                          where=(magnitude*weights > 0))
        step = score * coeff[:, None]
        centres = centres + step
        if np.all(np.linalg.norm(step, axis=1) <= tol*scale):
            return centres, iteration
    raise RuntimeError("Geometric median did not converge for every class.")


def evaluate(sample, test, truth):
    centres, iterations = geometric_medians(sample)
    distances = np.sum((test[:, None, :] - centres[None, :, :])**2, axis=2)
    return int(np.sum(distances.argmin(axis=1)==truth)), iterations


def mean_interval(values):
    """Student interval over independent corruption draws conditional on the data."""
    values = np.asarray(values, dtype=float)
    mean = values.mean()
    se = values.std(ddof=1)/np.sqrt(len(values)) if len(values)>1 else 0.
    radius = t.ppf(.975, len(values)-1)*se if len(values)>1 else 0.
    return [float(x) for x in (mean, se, mean-radius, mean+radius)]


def run(ml_dir, output, repeats=24):
    ml_dir = Path(ml_dir).resolve()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ml_dir))
    from classify_digits import (FRACTIONS, SCENARIOS, METHODS, SEED, load_dataset,
                                 prepare, replace_images, write_csv)
    train, test = load_dataset(ml_dir / "optdigits.zip")
    scores, test_scores, truth, _, _ = prepare(train, test)
    nclass, n, dim = scores.shape
    assert (nclass,n,dim,len(truth)) == (10,376,8,1797)
    with (ml_dir/"accuracy_runs.csv").open(encoding="utf-8-sig", newline="") as handle:
        reference = list(csv.DictReader(handle))
    counts = defaultdict(dict)
    methods = (*METHODS, "geometric_median")
    for row in reference:
        if int(row["repeat"]) < repeats:
            key = (row["scenario"], float(row["fraction"]), int(row["repeat"]))
            counts[key][row["method"]] = int(row["correct"])
            assert int(row["n_test"]) == len(truth)
    assert len(counts)==repeats*len(SCENARIOS)*len(FRACTIONS)
    clean, it_clean = evaluate(scores, test_scores, truth)
    rows = []
    for repeat in range(repeats):
        rng = np.random.default_rng(np.random.SeedSequence([SEED,1,repeat]))
        orders = np.stack([rng.permutation(n) for _ in range(nclass)])
        offsets = {"cyclic": np.ones(n, dtype=int), "mixed": rng.integers(1,nclass,size=n)}
        for scenario in SCENARIOS:
            for fraction in FRACTIONS:
                k = int(np.floor(n*fraction))
                correct, iterations = (clean,it_clean) if not k else evaluate(
                    replace_images(scores,orders,offsets[scenario],k), test_scores, truth)
                counts[scenario,fraction,repeat]["geometric_median"] = correct
                rows.append(dict(scenario=scenario,fraction=fraction,k_per_class=k,
                                 repeat=repeat,method="geometric_median",correct=correct,n_test=len(truth),
                                 accuracy=correct/len(truth),iterations=iterations))
    stats = []
    contrasts = []
    for scenario in SCENARIOS:
        for fraction in FRACTIONS:
            k=int(np.floor(n*fraction))
            draws=list(range(repeats)) if k else [0]
            groups = {method:100*np.array([counts[scenario,fraction,draw][method]
                                           for draw in draws], dtype=float)/len(truth)
                      for method in methods}
            for method,values in groups.items():
                avg,se,low,high = mean_interval(values)
                stats.append(dict(scenario=scenario,fraction=fraction,k_per_class=k,draws=len(draws),
                                  method=method,accuracy_percent=avg,mcse_points=se,
                                  ci95_low_percent=low if k else "",ci95_high_percent=high if k else "",
                                  p10_percent=np.quantile(values,.1),p90_percent=np.quantile(values,.9)))
            # The first contrast is directional minus geometric; all six paired
            # contrasts share exactly the same draws. No multiplicity correction.
            for first,second in itertools.combinations(
                    ["directional_median","geometric_median","coordinate_median","mean"],2):
                avg,se,low,high = mean_interval(groups[first]-groups[second])
                contrasts.append(dict(scenario=scenario,fraction=fraction,k_per_class=k,draws=len(draws),
                                      first=first,second=second,difference_points=avg,mcse_points=se,
                                      ci95_low_points=low if k else "",ci95_high_points=high if k else ""))
    write_csv(output/"geometric_runs.csv",rows)
    write_csv(output/"four_method_summary.csv",stats)
    write_csv(output/"paired_contrasts.csv",contrasts)
    metadata=dict(dimensions=dim,geometry="Euclidean distances in all eight unstandardized PCA scores",
                  solver="modified Weiszfeld, mean initialization, relative step tolerance 1e-11",
                  maximum_iterations_observed=max(r["iterations"] for r in rows),
                  clean_unique_draws=1, contaminated_draws=repeats, seed=SEED,
                  interval="Two-sided, unadjusted Student 95% intervals for Monte Carlo means "
                           "of accuracy or paired differences across corruption draws, conditional "
                           "on the fixed training and test images. No interval for the intact control.")
    (output/"geometric_metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    return stats,contrasts


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ml-dir",type=Path,default=Path("ml"))
    parser.add_argument("--output",type=Path,default=Path("digits"))
    parser.add_argument("--repeats",type=int,default=24)
    args=parser.parse_args()
    if args.repeats<2:
        parser.error("Specify at least two contamination draws.")
    run(args.ml_dir,args.output,args.repeats)
