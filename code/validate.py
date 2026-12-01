"""validate.py -- checks of the implementation (weights vs SLSQP primal; DR score consistency)."""
import numpy as np, json
from scipy.optimize import minimize
import hdipel as H, simdgp as S

# (a) dual weights vs direct primal optimisation
rng = np.random.default_rng(0)
n, d = 80, 30
G = rng.standard_normal((n, d)) + 0.15 * rng.standard_normal(d)
G = H.standardise_g(G)
delta = 0.5 * np.sqrt(np.log(d) / n)
for kind, lam in (("hell", 0.5), ("quad", 1.0)):
    p, info = H.solve_weights(G, delta, kind=kind, lam=lam)
    if kind == "hell":
        obj = lambda w: -(np.sum(np.log(w)) - lam * np.sum((np.sqrt(w) - 1) ** 2))
        bnd = [(1e-6, None)] * n
    else:
        obj = lambda w: 0.5 * np.sum((w - 1) ** 2)
        bnd = [(0, None)] * n
    cons = [{"type": "eq", "fun": lambda w: w.sum() - n},
            {"type": "ineq", "fun": lambda w: delta - G.T @ w / n},
            {"type": "ineq", "fun": lambda w: delta + G.T @ w / n}]
    r = minimize(obj, np.ones(n), bounds=bnd, constraints=cons, method="SLSQP",
                 options=dict(maxiter=2000, ftol=1e-12))
    print(kind, "converged", info["converged"], "max|n p_dual - w_slsqp| =",
          np.abs(n * p - r.x).max().round(5), " objective dual/slsqp:", obj(n * p).round(6), r.fun.round(6))

# (b) DR score with lasso nuisances, large n, low d: mean of phi close to tau_0
tr = json.load(open("results/truth.json"))
est = []
for rep in range(12):
    rng = np.random.default_rng(100 + rep)
    X, T, Dl, D = S.gen_data(4000, 20, 2, tr["2"]["cC"], rng)
    Z = np.c_[X, D]; pen = np.r_[np.ones(20, bool), False]
    lams = (0.005, 0.005, 0.002)
    bt = H.cox_fit(Z, T, Dl, pen, 0.005)[:20]
    phi, g = H.crossfit(X, T, Dl, D, S.TSTAR, 5, rng, lams, bt)
    est.append(phi.mean())
print("tau_0 =", round(tr["2"]["tau_gh"], 4), " mean of 12 DR estimates =", np.mean(est).round(4), "+/-", (np.std(est)/np.sqrt(12)).round(4), " sd of estimates", np.std(est).round(4))
