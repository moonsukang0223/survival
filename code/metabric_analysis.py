"""
metabric_analysis.py -- Section 6 and Section S9: effect of hormone therapy on 10-year
restricted mean overall survival in METABRIC, DR-Lasso vs C-EL vs HDI-PEL.
"""
import os, json, pickle, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.stats import norm
import hdipel as H

z = np.load("results/metabric.npz", allow_pickle=True)
X, T, Delta, D, er = z["X"], z["T"], z["Delta"], z["D"], z["er"]
n, d = X.shape
TSTAR, K, NSPLIT = 10.0, 5, 10
C_DELTAS = (0.5, 1.0)
Z = np.c_[X, D]; pen = np.r_[np.ones(d, bool), False]

t0 = time.time()
rng = np.random.default_rng(2026)
lam_ev = H.cox_cv_lambda(Z, T, Delta, pen, rng=rng)
lam_ce = H.cox_cv_lambda(Z, T, 1 - Delta, pen, rng=rng)
lam_ps = H.logit_cv_lambda(X, D, rng=rng)
bfull = H.cox_fit(Z, T, Delta, pen, lam_ev)
beta_tilde = bfull[:d]
print("penalties", lam_ev, lam_ce, lam_ps, "nnz beta~", int((beta_tilde != 0).sum()),
      "theta~", bfull[d], round(time.time() - t0), "s", flush=True)

splits = []
for s in range(NSPLIT):
    rs = np.random.default_rng(1000 + s)
    phi, g = H.crossfit(X, T, Delta, D, TSTAR, K, rs, (lam_ev, lam_ce, lam_ps), beta_tilde)
    res = {cd: H.all_estimators(phi, g, cd) for cd in C_DELTAS}
    # propensity range from the cross-fitted fits is not stored; recompute summary of phi
    res["phi_sd"] = phi.std(ddof=1)
    res["phi"] = phi
    splits.append(res)
    r = res[0.5]
    print(f"split {s}: DR {r['DR-Lasso']['est']:.3f} CEL {r['C-EL']['est']:.3f} HDI {r['HDI-PEL']['est']:.3f}"
          f"  conv {r['C-EL']['converged']},{r['HDI-PEL']['converged']}  J {r['_diag']['J']:.3f}"
          f" nviol {r['_diag']['nviol']}  {round(time.time()-t0)}s", flush=True)

# cross-fitted propensity scores (one split) for overlap diagnostics
rs = np.random.default_rng(1000)
fold = H.make_folds(n, K, rs)
ps = np.zeros(n)
for k in range(K):
    tr = fold != k
    a = H.logit_fit(X[tr], D[tr], lam_ps)
    ps[~tr] = 1 / (1 + np.exp(-(a[0] + X[~tr] @ a[1:])))

pickle.dump(dict(splits=splits, lam=(lam_ev, lam_ce, lam_ps), beta_tilde=beta_tilde, theta=bfull[d],
                 ps=ps), open("results/metabric_results.pkl", "wb"))


def agg(est, se):
    m = np.median(est)
    s = np.sqrt(np.median(se ** 2 + (est - m) ** 2))
    return m, s


summary = {}
for cd in C_DELTAS:
    for meth in ("DR-Lasso", "C-EL", "HDI-PEL"):
        e = np.array([sp[cd][meth]["est"] for sp in splits])
        s = np.array([sp[cd][meth]["se"] for sp in splits])
        m, se = agg(e, s)
        summary[f"{meth}|{cd}"] = dict(
            est=m, se=se, lo=m - 1.959964 * se, hi=m + 1.959964 * se,
            ess=float(np.median([sp[cd][meth]["ess"] for sp in splits])),
            maxw=float(np.median([sp[cd][meth]["maxw"] for sp in splits])),
            minw=float(np.median([sp[cd][meth]["minw"] for sp in splits])),
            l1=float(np.median([sp[cd][meth]["l1"] for sp in splits])),
            range=(float(e.min()), float(e.max())),
            conv=int(sum(sp[cd][meth]["converged"] for sp in splits)),
            binding=float(np.median([sp[cd][meth].get("binding", 0) for sp in splits])))
diag = dict(
    delta={cd: splits[0][cd]["_diag"]["delta"] for cd in C_DELTAS},
    J_med=float(np.median([sp[0.5]["_diag"]["J"] for sp in splits])),
    nviol_med=float(np.median([sp[0.5]["_diag"]["nviol"] for sp in splits])),
    nviol_c1_med=float(np.median([sp[1.0]["_diag"]["nviol"] for sp in splits])),
    expected_viol_noise=float(d * 2 * norm.sf(0.5 * np.sqrt(np.log(d)))),
    expected_viol_noise_c1=float(d * 2 * norm.sf(1.0 * np.sqrt(np.log(d)))),
    expected_max_noise=float(np.mean(np.abs(np.random.default_rng(5).standard_normal((4000, d))).max(1)) / np.sqrt(n)),
    hdi_minus_dr=[float(sp[0.5]["HDI-PEL"]["est"] - sp[0.5]["DR-Lasso"]["est"]) for sp in splits],
    cel_minus_hdi=[float(sp[0.5]["C-EL"]["est"] - sp[0.5]["HDI-PEL"]["est"]) for sp in splits],
    phi_sd_med=float(np.median([sp["phi_sd"] for sp in splits])),
    ps_range=(float(ps.min()), float(ps.max())),
    ps_frac_extreme=float(np.mean((ps < 0.05) | (ps > 0.95))),
    n=n, treated=int(D.sum()), deaths10=int(np.sum((Delta > 0) & (T <= TSTAR))),
    er_pos_treated=float(np.mean(er[(D == 1) & np.isin(er, ["Positive", "Negative"])] == "Positive")),
    nnz_beta=int((beta_tilde != 0).sum()))
json.dump(dict(summary=summary, diag=diag), open("results/metabric_summary.json", "w"), indent=1, default=float)
print(json.dumps(dict(summary=summary, diag=diag), indent=1, default=float))
