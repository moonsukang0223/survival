"""
simrun.py -- one replication of the simulation design (Section 5 / Section S8).
"""
import numpy as np, time
import hdipel as H
import simdgp as S


def one_rep(scen, n, d, cC, seed, c_deltas=(0.5,), K=5, kinds=("hell", "quad"), lam_hell=0.5):
    rng = np.random.default_rng(seed)
    X, T, Delta, D = S.gen_data(n, d, scen, cC, rng)
    Z = np.c_[X, D]
    pen = np.r_[np.ones(d, bool), False]
    # penalties: 5-fold CV on the full sample, then reused in every fold
    lam_ev = H.cox_cv_lambda(Z, T, Delta, pen, rng=rng)
    lam_ce = H.cox_cv_lambda(Z, T, 1 - Delta, pen, rng=rng)
    lam_ps = H.logit_cv_lambda(X, D, rng=rng)
    beta_tilde = H.cox_fit(Z, T, Delta, pen, lam_ev)[:d]       # full-sample lasso Cox
    phi, g = H.crossfit(X, T, Delta, D, S.TSTAR, K, rng, (lam_ev, lam_ce, lam_ps), beta_tilde)
    out = {}
    for cd in c_deltas:
        out[cd] = H.all_estimators(phi, g, cd, lam_hell=lam_hell, kinds=kinds)
    out["cens"] = 1 - Delta.mean()
    out["nnz_beta"] = int(np.sum(beta_tilde != 0))
    return out


if __name__ == "__main__":
    import json
    tr = json.load(open("results/truth.json"))
    for sc in (1, 2):
        t0 = time.time()
        r = one_rep(sc, 300, 1200, tr[str(sc)]["cC"], 11)
        print(sc, round(time.time() - t0, 1), "s")
        for k, v in r[0.5].items():
            print("  ", k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()})
        print("  cens", r["cens"], "nnz", r["nnz_beta"])
