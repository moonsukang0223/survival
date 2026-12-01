"""
hdipel.py -- Numerical implementation of the cross-fitted HDI-PEL estimator of the
RMST difference (Sections 2-4 of the paper), together with the DR-Lasso and C-EL
comparators.  Pure NumPy/SciPy; no survival packages are needed.

Components
  * lasso Cox model (Breslow ties) and lasso logistic model, fitted by FISTA with
    backtracking; treatment coefficient / intercept unpenalised; K-fold CV
    (cross-validated partial likelihood of Verweij & van Houwelingen for Cox,
    binomial deviance for logistic)
  * the doubly robust RMST score phi of eq. (4)
  * the Cox-type balancing function g_i of eqs. (5)-(6)
  * the Hellinger weight map varpi_lambda (Proposition 2) and the dual
        min_{xi,gamma} n^{-1} sum_i phi*_lambda(xi + gamma'g_i) + xi + delta ||gamma||_1
    solved by accelerated proximal gradient (two-step estimator, eq. (10));
  * the chi-square (C-EL / Euclidean likelihood) weights with map (1-u/lambda_Q)_+
  * Algorithm 1 (cross-fitting, estimate, variance, Wald interval)
"""
import numpy as np

# ----------------------------------------------------------------------------
# generic FISTA with backtracking for  f(b) + lam * sum_{j in pen} |b_j|
# ----------------------------------------------------------------------------

def _soft(x, t):
    return np.sign(x) * np.maximum(np.abs(x) - t, 0.0)


def fista(fgrad, b0, lam, pen, L0=1.0, maxit=500, tol=1e-6):
    """Minimise f(b) + lam*||b[pen]||_1.  fgrad(b) -> (f, grad)."""
    b = b0.copy(); y = b.copy(); tk = 1.0; L = L0; nrestart = 0
    fb, _ = fgrad(b)
    obj_old = fb + lam * np.abs(b[pen]).sum()
    for it in range(maxit):
        fy, gy = fgrad(y)
        while True:
            z = y - gy / L
            z[pen] = _soft(z[pen], lam / L)
            fz, _ = fgrad(z)
            dz = z - y
            if fz <= fy + gy @ dz + 0.5 * L * (dz @ dz) + 1e-12:
                break
            L *= 2.0
        obj = fz + lam * np.abs(z[pen]).sum()
        if obj > obj_old:                       # adaptive restart (no update)
            tk = 1.0; y = b.copy(); nrestart += 1
            if nrestart > 3:                    # stagnation at rounding level
                break
            continue
        nrestart = 0
        tn = 0.5 * (1 + np.sqrt(1 + 4 * tk * tk))
        y = z + ((tk - 1) / tn) * (z - b)
        conv = abs(obj_old - obj) <= tol * max(1.0, abs(obj))
        b, tk, obj_old = z, tn, obj
        if conv and it > 5:
            break
        L *= 0.9                                 # let the step grow again
    return b, L


# ----------------------------------------------------------------------------
# lasso Cox model
# ----------------------------------------------------------------------------

class _CoxPrep:
    def __init__(self, time, event):
        self.order = np.argsort(time, kind="mergesort")
        self.t = time[self.order]
        self.e = event[self.order].astype(float)
        self.first = np.searchsorted(self.t, self.t, side="left")
        self.n = len(time)


def _cox_fg(b, Z, P):
    """Mean negative log partial likelihood (Breslow) and gradient; Z ordered."""
    lp = Z @ b
    c = lp.max()
    w = np.exp(lp - c)
    S0 = np.cumsum(w[::-1])[::-1]
    S0f = S0[P.first]
    ev = P.e > 0
    loss = -(np.sum(lp[ev] - c - np.log(S0f[ev]))) / P.n
    acc = np.zeros(P.n)
    np.add.at(acc, P.first[ev], 1.0 / S0f[ev])
    cc = np.cumsum(acc)
    grad = -(Z.T @ (P.e - w * cc)) / P.n
    return loss, grad


def cox_loglik(b, Z, time, event):
    """Log partial likelihood (sum scale)."""
    P = _CoxPrep(time, event)
    l, _ = _cox_fg(b, Z[P.order], P)
    return -l * P.n


def _cox_path(Z, time, event, pen, lams, maxit=300):
    P = _CoxPrep(time, event)
    Zo = Z[P.order]
    f = lambda b: _cox_fg(b, Zo, P)
    b = np.zeros(Z.shape[1]); L = 1.0
    out = []
    for lam in lams:
        b, L = fista(f, b, lam, pen, L0=L, maxit=maxit)
        out.append(b.copy())
    return out


def cox_lambda_max(Z, time, event, pen):
    P = _CoxPrep(time, event)
    Zo = Z[P.order]
    f = lambda b: _cox_fg(b, Zo, P)
    b, _ = fista(f, np.zeros(Z.shape[1]), 1e10, pen, maxit=200)   # unpenalised part only
    _, g = f(b)
    return np.abs(g[pen]).max()


def cox_cv_lambda(Z, time, event, pen, nfolds=5, nlam=12, ratio=0.05, rng=None):
    """Choose the lasso penalty by K-fold cross-validated partial likelihood."""
    rng = np.random.default_rng(rng)
    lmax = cox_lambda_max(Z, time, event, pen)
    lams = lmax * np.logspace(0, np.log10(ratio), nlam)
    n = len(time)
    fold = rng.permutation(np.arange(n) % nfolds)
    cvl = np.zeros(nlam)
    for k in range(nfolds):
        tr = fold != k
        path = _cox_path(Z[tr], time[tr], event[tr], pen, lams)
        for j, b in enumerate(path):
            cvl[j] += cox_loglik(b, Z, time, event) - cox_loglik(b, Z[tr], time[tr], event[tr])
    return lams[int(np.argmax(cvl))]


def cox_fit(Z, time, event, pen, lam):
    """Lasso Cox fit at penalty lam (warm-started path from lambda_max)."""
    lmax = cox_lambda_max(Z, time, event, pen)
    lams = np.unique(np.r_[lmax * np.logspace(0, np.log10(max(lam / lmax, 1e-3)), 8), lam])[::-1]
    lams = lams[lams >= lam - 1e-15]
    return _cox_path(Z, time, event, pen, lams)[-1]


def breslow(Z, b, time, event, tmax=np.inf):
    """Breslow jumps at distinct event times <= tmax: returns (times, dLambda)."""
    lp = Z @ b
    w = np.exp(lp)
    o = np.argsort(time, kind="mergesort")
    t, e, w = time[o], event[o], w[o]
    S0 = np.cumsum(w[::-1])[::-1]
    ut = np.unique(t[(e > 0) & (t <= tmax)])
    first = np.searchsorted(t, ut, side="left")
    dcount = np.bincount(np.searchsorted(ut, t[(e > 0) & (t <= tmax)]), minlength=len(ut))
    return ut, dcount / S0[first]


# ----------------------------------------------------------------------------
# lasso logistic model (intercept unpenalised)
# ----------------------------------------------------------------------------

def _logit_fg(b, Z1, y):
    eta = Z1 @ b
    loss = np.mean(np.logaddexp(0, eta) - y * eta)
    p = 1 / (1 + np.exp(-eta))
    return loss, Z1.T @ (p - y) / len(y)


def logit_path(X, y, lams, maxit=300):
    Z1 = np.c_[np.ones(len(y)), X]
    pen = np.r_[False, np.ones(X.shape[1], bool)]
    f = lambda b: _logit_fg(b, Z1, y)
    b = np.zeros(Z1.shape[1]); b[0] = np.log(y.mean() / (1 - y.mean())); L = 1.0
    out = []
    for lam in lams:
        b, L = fista(f, b, lam, pen, L0=L, maxit=maxit)
        out.append(b.copy())
    return out


def logit_lambda_max(X, y):
    return np.abs(X.T @ (y - y.mean())).max() / len(y)


def logit_cv_lambda(X, y, nfolds=5, nlam=12, ratio=0.05, rng=None):
    rng = np.random.default_rng(rng)
    lmax = logit_lambda_max(X, y)
    lams = lmax * np.logspace(0, np.log10(ratio), nlam)
    fold = rng.permutation(np.arange(len(y)) % nfolds)
    dev = np.zeros(nlam)
    for k in range(nfolds):
        tr = fold != k
        path = logit_path(X[tr], y[tr], lams)
        for j, b in enumerate(path):
            eta = b[0] + X[~tr] @ b[1:]
            dev[j] += np.sum(np.logaddexp(0, eta) - y[~tr] * eta)
    return lams[int(np.argmin(dev))]


def logit_fit(X, y, lam):
    lmax = logit_lambda_max(X, y)
    lams = lmax * np.logspace(0, np.log10(max(lam / lmax, 1e-3)), 8)
    return logit_path(X, y, lams)[-1]


# ----------------------------------------------------------------------------
# nuisance fit on a training fold
# ----------------------------------------------------------------------------

class Nuisance:
    """Out-of-fold nuisance estimates eta^(-k) = (pi, G, mu) plus (theta, Lambda)."""

    def __init__(self, X, T, Delta, D, tstar, lam_ev, lam_ce, lam_ps):
        n, d = X.shape
        Z = np.c_[X, D]
        pen = np.r_[np.ones(d, bool), False]
        # event-time Cox model
        b = cox_fit(Z, T, Delta, pen, lam_ev)
        self.beta, self.theta = b[:d], b[d]
        self.ev_t, self.ev_dL = breslow(Z, b, T, Delta, tstar)
        # censoring-time Cox model
        bc = cox_fit(Z, T, 1 - Delta, pen, lam_ce)
        self.betac, self.thetac = bc[:d], bc[d]
        self.ce_t, self.ce_dL = breslow(Z, bc, T, 1 - Delta, np.inf)
        self.ce_cum = np.cumsum(self.ce_dL)
        # propensity
        a = logit_fit(X, D.astype(float), lam_ps)
        self.ps_coef = a
        # training data kept for the risk-set average xbar(t, beta)
        self.Xtr, self.Ttr, self.Dtr = X, T, D
        self.tstar = tstar

    def pi(self, X, lo=0.02, hi=0.98):
        eta = self.ps_coef[0] + X @ self.ps_coef[1:]
        return np.clip(1 / (1 + np.exp(-eta)), lo, hi)

    def G_minus(self, X, a, s, floor):
        """G(s- | X, a) for matrix of times s (n x m) or vector s (n)."""
        idx = np.searchsorted(self.ce_t, s, side="left")      # jumps strictly before s
        cum = np.r_[0.0, self.ce_cum][idx]
        h = np.exp(X @ self.betac + self.thetac * a)
        h = h.reshape((-1,) + (1,) * (np.ndim(s) - 1))
        return np.maximum(np.exp(-h * cum), floor)


# ----------------------------------------------------------------------------
# doubly robust RMST score, eq. (4)
# ----------------------------------------------------------------------------

def dr_score(nu, X, T, Delta, D, G_floor=0.05):
    """Returns phi = phi1 - phi0 and dict of auxiliaries for the test observations."""
    ts = nu.tstar
    s = nu.ev_t                       # event jump times <= t*
    dL = nu.ev_dL
    m = len(s)
    grid = np.r_[0.0, s, ts]          # s_0=0 < s_1..s_m <= t*
    ds = np.diff(grid)                # length m+1
    Lgrid = np.r_[0.0, np.cumsum(dL)]  # Lambda(s_k), k=0..m
    pi1 = nu.pi(X)
    out = {}
    phi = np.zeros(len(T))
    kT = np.searchsorted(grid[:-1], T, side="right") - 1      # interval containing T_i
    kT = np.clip(kT, 0, m)
    jump = (Delta > 0) & (T <= ts)
    for a in (0, 1):
        h = np.exp(X @ nu.beta + nu.theta * a)
        Mu = np.exp(-np.outer(h, Lgrid))                      # n x (m+1)
        seg = Mu * ds
        tail = np.cumsum(seg[:, ::-1], axis=1)[:, ::-1]        # int_{s_k}^{t*} mu
        mres = tail[:, 0]
        tail_ext = np.c_[tail, np.zeros(len(T))]
        # compensator: sum_{k>=1, s_k <= min(T_i, t*)} r(s_k)/G(s_k-) h dL_k
        r = tail[:, 1:] / Mu[:, 1:]                             # n x m
        Gm = nu.G_minus(X, a, np.broadcast_to(s, (len(T), m)), G_floor)
        atrisk = s[None, :] <= T[:, None]
        comp = np.sum(np.where(atrisk, r / Gm * (h[:, None] * dL[None, :]), 0.0), axis=1)
        # jump term at T_i
        rows = np.arange(len(T))
        muT = Mu[rows, kT]
        intT = tail_ext[rows, kT + 1] + muT * (grid[np.minimum(kT + 1, m + 1)] - np.minimum(T, ts))
        rT = intT / muT
        GT = nu.G_minus(X, a, T, G_floor)
        jt = np.where(jump, rT / GT, 0.0)
        pia = pi1 if a == 1 else 1 - pi1
        phia = mres - (D == a) / pia * (jt - comp)
        phi += phia if a == 1 else -phia
        out[f"mu{a}_tstar"] = Mu[:, m]
        out[f"m{a}"] = mres
    out["pi"] = pi1
    out["G_T"] = nu.G_minus(X, D, T, G_floor)          # G(T_i- | X_i, D_i)
    return phi, out


# ----------------------------------------------------------------------------
# balancing function g_i, eqs. (5)-(6)
# ----------------------------------------------------------------------------

def balancing_fn(nu, beta_tilde, X, T, Delta, D, aux):
    ts = nu.tstar
    s, dL = nu.ev_t, nu.ev_dL
    # risk-set average xbar(t, beta~) on the training fold with theta^(-k)
    o = np.argsort(nu.Ttr, kind="mergesort")
    Tt = nu.Ttr[o]
    W = np.exp(nu.Xtr[o] @ beta_tilde + nu.theta * nu.Dtr[o])
    S0 = np.cumsum(W[::-1])[::-1]
    S1 = np.cumsum((W[:, None] * nu.Xtr[o])[::-1], axis=0)[::-1]
    S0 = np.r_[S0, 1.0]; S1 = np.vstack([S1, np.zeros(S1.shape[1])])

    def xbar(t):
        i = np.searchsorted(Tt, t, side="left")
        return S1[i] / S0[i][:, None]

    xb_s = xbar(s)                                  # m x d
    C = np.vstack([np.zeros(X.shape[1]), np.cumsum(xb_s * dL[:, None], axis=0)])
    Lc = np.r_[0.0, np.cumsum(dL)]
    tm = np.minimum(T, ts)
    idx = np.searchsorted(s, tm, side="right")      # number of jumps <= min(T,t*)
    lp = np.exp(X @ beta_tilde + nu.theta * D)
    jump = ((Delta > 0) & (T <= ts)).astype(float)
    first = jump[:, None] * (X - xbar(T)) - lp[:, None] * (X * Lc[idx][:, None] - C[idx])
    pi = aux["pi"]
    resid = jump / aux["G_T"] * (D - pi) / (pi * (1 - pi)) + aux["mu1_tstar"] - aux["mu0_tstar"]
    return first + X * resid[:, None]


# ----------------------------------------------------------------------------
# weights: Hellinger map and chi-square map, dual by accelerated prox-gradient
# ----------------------------------------------------------------------------

def hell_chi(u, lam):
    return 0.5 * (np.sqrt(lam * lam + 4 * (u + lam)) - lam)


def hell_map(u, lam):
    """Hellinger weight map varpi_lambda(u) = chi(u)^{-2}, u > -lam."""
    return hell_chi(u, lam) ** -2


def hell_conj(u, lam):
    """phi*_lambda(u) = log w - lam (sqrt w - 1)^2 - u w at w = varpi(u)."""
    c = hell_chi(u, lam)
    return -2 * np.log(c) - lam * (1 / c - 1) ** 2 - u / c ** 2


def quad_map(u, lq):
    return np.maximum(1 - u / lq, 0.0)


def quad_conj(u, lq):
    w = quad_map(u, lq)
    return -0.5 * lq * (w - 1) ** 2 - u * w


def solve_weights(G, delta, kind="hell", lam=0.5, maxit=30000, tol=1e-7):
    """Two-step weights: maximise L_lambda(p) (or -sum (np_i-1)^2 for kind='quad')
    s.t. ||sum_i p_i G_i||_inf <= delta.  Returns (p, info)."""
    n, d = G.shape
    if kind == "hell":
        conj, wmap, x0, lower = (lambda u: hell_conj(u, lam)), (lambda u: hell_map(u, lam)), 1.0, -lam
    else:
        conj, wmap, x0, lower = (lambda u: quad_conj(u, lam)), (lambda u: quad_map(u, lam)), 0.0, -np.inf
    # uniform weights feasible?  (Proposition 4(i))
    J = np.abs(G.mean(0)).max()
    if J <= delta:
        return np.full(n, 1 / n), dict(converged=True, J=J, iters=0, binding=0)

    def f(x):
        u = x[0] + G @ x[1:]
        if np.any(u <= lower + 1e-12):
            return np.inf, None
        w = wmap(u)
        val = conj(u).mean() + x[0]
        g = np.r_[1 - w.mean(), -(G.T @ w) / n]
        return val, g

    x = np.r_[x0, np.zeros(d)]
    y = x.copy(); tk = 1.0
    L = 2.0 * (1 + (G * G).sum() / n / max(d, 1)) * (1 + np.sqrt(d / n)) ** 2
    fx, _ = f(x)
    obj_old = fx + delta * np.abs(x[1:]).sum()
    converged = False; nrestart = 0
    for it in range(maxit):
        fy, gy = f(y)
        if not np.isfinite(fy):
            y = x.copy(); tk = 1.0; fy, gy = f(y)
        while True:
            z = y - gy / L
            z[1:] = _soft(z[1:], delta / L)
            fz, _ = f(z)
            dz = z - y
            if np.isfinite(fz) and fz <= fy + gy @ dz + 0.5 * L * (dz @ dz) + 1e-13:
                break
            L *= 2.0
            if L > 1e12:
                break
        obj = fz + delta * np.abs(z[1:]).sum()
        if obj > obj_old + 1e-14:               # adaptive restart; x is kept
            tk = 1.0; y = x.copy(); nrestart += 1
        else:
            nrestart = 0
            tn = 0.5 * (1 + np.sqrt(1 + 4 * tk * tk))
            y = z + ((tk - 1) / tn) * (z - x)
            x, tk, obj_old = z, tn, obj
        if it % 25 == 0 or nrestart > 3:
            u = x[0] + G @ x[1:]
            w = wmap(u); p = w / w.sum()
            bal = G.T @ p
            viol = np.abs(bal).max() - delta
            g1 = abs(w.mean() - 1)
            act = x[1:] != 0
            slack = np.abs(bal[act] - delta * np.sign(x[1:][act])).max() if act.any() else 0.0
            # duality gap (Proposition 2(iii)): dual value minus primal value at w
            primal = np.sum(np.log(w)) - lam * np.sum((np.sqrt(w) - 1) ** 2) if kind == "hell" \
                else -0.5 * lam * np.sum((w - 1) ** 2)
            gap = n * obj_old - primal
            if viol <= 1e-3 * delta and g1 < 1e-5 and (slack < 1e-3 * delta or gap <= 1e-6 * max(1.0, abs(primal))):
                converged = True; break
            if np.abs(x[1:]).sum() > 1e8 or nrestart > 3:     # divergence / stall
                break
        L *= 0.95
    u = x[0] + G @ x[1:]
    w = wmap(u); p = w / w.sum()
    bal = G.T @ p
    info = dict(converged=converged, J=J, iters=it, viol=np.abs(bal).max() - delta, gap=n * obj_old - (
                np.sum(np.log(np.maximum(w, 1e-300))) - lam * np.sum((np.sqrt(w) - 1) ** 2) if kind == "hell"
                else -0.5 * lam * np.sum((w - 1) ** 2)),
                binding=int(np.sum(x[1:] != 0)), gamma_l1=np.abs(x[1:]).sum())
    return p, info


# ----------------------------------------------------------------------------
# Algorithm 1: cross-fitted DR-Lasso, C-EL and HDI-PEL
# ----------------------------------------------------------------------------

def make_folds(n, K, rng):
    return rng.permutation(np.arange(n) % K)


def crossfit(X, T, Delta, D, tstar, K, rng, lams, beta_tilde=None, G_floor=0.05):
    """Step (1) of Algorithm 1.  lams = (lam_ev, lam_ce, lam_ps).
    Returns phi_hat (n,), balancing matrix g (n,d)."""
    n, d = X.shape
    fold = make_folds(n, K, rng)
    phi = np.zeros(n); g = np.zeros((n, d))
    for k in range(K):
        te = fold == k; tr = ~te
        nu = Nuisance(X[tr], T[tr], Delta[tr], D[tr], tstar, *lams)
        ph, aux = dr_score(nu, X[te], T[te], Delta[te], D[te], G_floor)
        phi[te] = ph
        g[te] = balancing_fn(nu, beta_tilde, X[te], T[te], Delta[te], D[te], aux)
    return phi, g


def standardise_g(g):
    sd = g.std(0, ddof=1)
    keep = sd > 1e-10
    return g[:, keep] / sd[keep]


def estimate(phi, p, z=1.959964):
    n = len(phi)
    tau = np.sum(p * phi)
    sig = np.sqrt(np.sum(p * (phi - tau) ** 2))
    se = sig / np.sqrt(n)
    return dict(est=tau, se=se, lo=tau - z * se, hi=tau + z * se,
                l1=np.abs(p - 1 / n).sum(), maxw=n * p.max(), minw=n * p.min(),
                ess=1 / (n * np.sum(p * p)))


def all_estimators(phi, g, c_delta, lam_hell=0.5, lam_q=1.0, kinds=("hell", "quad")):
    n = len(phi)
    Gs = standardise_g(g)
    d = Gs.shape[1]
    delta = c_delta * np.sqrt(np.log(d) / n)
    res = {"DR-Lasso": estimate(phi, np.full(n, 1 / n))}
    res["DR-Lasso"]["converged"] = True
    J = np.abs(Gs.mean(0)).max()
    nviol = int(np.sum(np.abs(Gs.mean(0)) > delta))
    for kind in kinds:
        p, info = solve_weights(Gs, delta, kind=kind, lam=lam_hell if kind == "hell" else lam_q)
        r = estimate(phi, p)
        r.update(converged=info["converged"], binding=info["binding"])
        res["HDI-PEL" if kind == "hell" else "C-EL"] = r
    res["_diag"] = dict(J=J, delta=delta, nviol=nviol, d=d)
    return res
