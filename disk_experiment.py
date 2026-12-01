import numpy as np
from scipy.optimize import linprog

rng = np.random.default_rng(20261127)
n, runs, radius = 101, 1000, 2.
scale = np.sqrt([4., 3.])
theta = np.array([.8, -.4])
u = np.ones(2) / np.sqrt(2.)
a = 2 * np.pi * np.arange(16) / 16
U = np.column_stack((np.cos(a), np.sin(a)))
A = np.c_[np.vstack([U, -U]), -np.ones(32)]
loss = {k: [] for k in (0, 20, 45)}
for _ in range(runs):
    Z = rng.standard_normal((n, 2)) + theta / scale
    order = np.argsort(Z @ u)
    for k in loss:
        Y = Z.copy()
        Y[order[:k]] = theta / scale + 20 * u
        med = np.median(Y @ U.T, axis=0)
        fit = linprog([0, 0, 1], A_ub=A, b_ub=np.r_[med, -med],
                      bounds=[(None, None)] * 2 + [(0, None)],
                      method="highs-ds")
        assert fit.success
        T = scale * np.vstack([fit.x[:2], Y.mean(axis=0)])
        T *= np.minimum(1., radius / np.maximum(
            np.linalg.norm(T, axis=1), 1.e-15))[:, None]
        loss[k].append(np.sum((T - theta)**2, axis=1))
for k, v in loss.items():
    print(k, np.mean(v, axis=0), np.std(v, axis=0, ddof=1)/np.sqrt(runs))
