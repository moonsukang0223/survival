"""
simdgp.py -- data-generating processes of Section 5 (Scenarios 1-5) and of the
tolerance study (Section S8), true values tau_0 and calibration of the censoring
constant c_C.
"""
import numpy as np

RHO = 0.6
TSTAR = 3.0


def gen_X(n, d, rng):
    """N(0, Omega), Omega_jl = 0.6^|j-l| (AR(1) recursion)."""
    E = rng.standard_normal((n, d))
    X = np.empty((n, d))
    X[:, 0] = E[:, 0]
    s = np.sqrt(1 - RHO ** 2)
    for j in range(1, d):
        X[:, j] = RHO * X[:, j - 1] + s * E[:, j]
    return X


def lin_event(X):
    return 0.5 * X[:, 0] - 0.4 * X[:, 1] + 0.3 * X[:, 2] + 0.3 * X[:, 3] - 0.3 * X[:, 4]


def upsilon(X, D, scen):
    if scen == 3:
        return 0.3 * (X[:, 0] ** 2 - 1) + 0.5 * X[:, 1] * D
    if scen == 5:
        return 0.6 * X[:, 0] * D
    return np.zeros(len(X))


def logit_ps(X, scen):
    if scen == 1:
        return 1.8 * X[:, 0] - 1.2 * X[:, 1] + 0.8 * X[:, 2]
    base = X[:, 0] - 0.8 * X[:, 1] + 0.5 * X[:, 2]
    if scen == 4:
        return base + 0.6 * (X[:, 0] ** 2 - 1) + 0.6 * X[:, 1] * X[:, 2]
    return base


def event_rate(X, D, scen):
    return 0.2 * np.exp(-0.5 * D + lin_event(X) + upsilon(X, D, scen))


def gen_data(n, d, scen, cC, rng):
    X = gen_X(n, d, rng)
    p = 1 / (1 + np.exp(-logit_ps(X, scen)))
    D = (rng.uniform(size=n) < p).astype(float)
    Tt = rng.exponential(1 / event_rate(X, D, scen))
    C = rng.exponential(1 / (cC * np.exp(0.3 * X[:, 0] - 0.2 * D)))
    T = np.minimum(Tt, C)
    Delta = (Tt <= C).astype(float)
    return X, T, Delta, D


def _rmst_exp(rate, t=TSTAR):
    return (1 - np.exp(-rate * t)) / rate


def true_tau(scen, N=4_000_000, seed=1, chunks=10):
    """tau_0 by Monte Carlo over the 5 relevant covariates (closed-form RMST)."""
    rng = np.random.default_rng(seed)
    acc = []
    for _ in range(chunks):
        X = gen_X(N // chunks, 5, rng)
        one, zero = np.ones(len(X)), np.zeros(len(X))
        acc.append(_rmst_exp(event_rate(X, one, scen)) - _rmst_exp(event_rate(X, zero, scen)))
    a = np.concatenate(acc)
    return a.mean(), a.std() / np.sqrt(len(a))


def true_tau_gh(scen, nodes=14):
    """tau_0 by tensor Gauss-Hermite quadrature over (X1,...,X5)."""
    x, w = np.polynomial.hermite_e.hermegauss(nodes)
    w = w / w.sum()
    grids = np.meshgrid(*([x] * 5), indexing="ij")
    Z = np.stack([g.ravel() for g in grids], 1)
    W = np.prod(np.stack([w[np.searchsorted(x, g.ravel())] for g in grids], 1), 1)
    # map independent N(0,1) to AR(1) covariates
    X = np.empty_like(Z)
    X[:, 0] = Z[:, 0]
    for j in range(1, 5):
        X[:, j] = RHO * X[:, j - 1] + np.sqrt(1 - RHO ** 2) * Z[:, j]
    one, zero = np.ones(len(X)), np.zeros(len(X))
    v = _rmst_exp(event_rate(X, one, scen)) - _rmst_exp(event_rate(X, zero, scen))
    return float(np.sum(W * v))


def censor_rate(scen, cC, N=400_000, seed=2):
    rng = np.random.default_rng(seed)
    X = gen_X(N, 5, rng)
    p = 1 / (1 + np.exp(-logit_ps(X, scen)))
    D = (rng.uniform(size=N) < p).astype(float)
    Tt = rng.exponential(1 / event_rate(X, D, scen))
    C = rng.exponential(1 / (cC * np.exp(0.3 * X[:, 0] - 0.2 * D)))
    return np.mean(C < Tt)


def calibrate_cC(scen, target):
    lo, hi = 1e-3, 5.0
    for _ in range(40):
        mid = np.sqrt(lo * hi)
        if censor_rate(scen, mid) < target:
            lo = mid
        else:
            hi = mid
    return np.sqrt(lo * hi)


if __name__ == "__main__":
    import json
    out = {}
    for sc in range(1, 6):
        tau_gh = true_tau_gh(sc)
        tau_mc, se = true_tau(sc)
        target = 0.46 if sc == 2 else 0.31
        cC = calibrate_cC(sc, target)
        out[sc] = dict(tau_gh=tau_gh, tau_mc=tau_mc, mc_se=se, cC=cC,
                       cens=censor_rate(sc, cC, seed=9))
        print(sc, out[sc], flush=True)
    # tolerance study: censoring hazard 0.15 exp(0.3X1-0.2D), treatment models of Sc 2 (A) and 1 (B)
    out["tolA_cens"] = censor_rate(2, 0.15)
    out["tolB_cens"] = censor_rate(1, 0.15)
    print(out["tolA_cens"], out["tolB_cens"])
    json.dump(out, open("/home/claude/code/results/truth.json", "w"), indent=1)
