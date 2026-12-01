"""summarise_sims.py -- Tables 1 and S1 from the saved replications."""
import json, pickle, os, numpy as np

tr = json.load(open("results/truth.json"))


def stats(rows, meth, tau0, key):
    ok = [r for r in rows if "error" not in r and r[key][meth]["converged"]]
    est = np.array([r[key][meth]["est"] for r in ok])
    lo = np.array([r[key][meth]["lo"] for r in ok]); hi = np.array([r[key][meth]["hi"] for r in ok])
    err = est - tau0; R = len(err)
    rmse = np.sqrt(np.mean(err ** 2))
    cp = np.mean((lo <= tau0) & (tau0 <= hi))
    g = lambda f: float(np.mean([r[key][meth][f] for r in ok]))
    return dict(R=R, bias=err.mean(), bias_se=err.std(ddof=1) / np.sqrt(R), rmse=rmse,
                rmse_se=np.std(err ** 2, ddof=1) / (2 * rmse * np.sqrt(R)), cp=cp,
                cp_se=np.sqrt(cp * (1 - cp) / R), width=float(np.mean(hi - lo)),
                l1=g("l1"), maxw=g("maxw"), minw=g("minw"), ess=g("ess"))


out = {}
for sc in range(1, 6):
    f = f"results/main_s{sc}.pkl"
    if not os.path.exists(f):
        continue
    rows = pickle.load(open(f, "rb"))
    tau0 = tr[str(sc)]["tau_gh"]
    nerr = sum("error" in r for r in rows)
    good = [r for r in rows if "error" not in r]
    res = {m: stats(rows, m, tau0, 0.5) for m in ("DR-Lasso", "C-EL", "HDI-PEL")}
    res["_"] = dict(errors=nerr,
                    nonconv={m: sum(not r[0.5][m]["converged"] for r in good) for m in ("C-EL", "HDI-PEL")},
                    J=float(np.mean([r[0.5]["_diag"]["J"] for r in good])),
                    delta=good[0][0.5]["_diag"]["delta"],
                    nviol=float(np.mean([r[0.5]["_diag"]["nviol"] for r in good])),
                    cens=float(np.mean([r["cens"] for r in good])),
                    nnz=float(np.mean([r["nnz_beta"] for r in good])),
                    binding={m: float(np.mean([r[0.5][m]["binding"] for r in good])) for m in ("C-EL", "HDI-PEL")})
    # common replications (both weighted solvers converged) for a paired comparison
    com = [r for r in good if r[0.5]["C-EL"]["converged"] and r[0.5]["HDI-PEL"]["converged"]]
    res["_"]["paired"] = {m: stats(com, m, tau0, 0.5) for m in ("DR-Lasso", "C-EL", "HDI-PEL")}
    out[f"S{sc}"] = res
    print(f"Scenario {sc} (tau0={tau0:.4f}) errors={nerr} {res['_']['nonconv']} cens={res['_']['cens']:.3f} "
          f"J={res['_']['J']:.3f} delta={res['_']['delta']:.4f} nviol={res['_']['nviol']:.0f} nnz={res['_']['nnz']:.1f} bind={res['_']['binding']}")
    for m in ("DR-Lasso", "C-EL", "HDI-PEL"):
        s = res[m]
        print(f"  {m:9s} R={s['R']} bias {s['bias']:+.3f} ({s['bias_se']:.3f})  RMSE {s['rmse']:.3f} ({s['rmse_se']:.3f})"
              f"  CP {s['cp']:.2f} ({s['cp_se']:.3f})  width {s['width']:.3f}  l1 {s['l1']:.3f} maxw {s['maxw']:.2f} minw {s['minw']:.2f} ess {s['ess']:.3f}")
    for m in ("C-EL", "HDI-PEL"):
        print(f"   RMSE reduction {m}: {100*(1-res[m]['rmse']/res['DR-Lasso']['rmse']):.1f}%")

for setting in ("A", "B"):
    for d in (100, 400):
        f = f"results/tol_{setting}_d{d}.pkl"
        if not os.path.exists(f):
            continue
        rows = pickle.load(open(f, "rb"))
        tau0 = tr["2"]["tau_gh"]
        good = [r for r in rows if "error" not in r]
        res = {"Unweighted": stats(rows, "DR-Lasso", tau0, 0.5)}
        for cd in (0.5, 1.0):
            res[f"HDI {cd}"] = stats(rows, "HDI-PEL", tau0, cd)
            res[f"HDI {cd}"]["nonconv"] = sum(not r[cd]["HDI-PEL"]["converged"] for r in good)
            res[f"HDI {cd}"]["nviol"] = float(np.mean([r[cd]["_diag"]["nviol"] for r in good]))
            res[f"HDI {cd}"]["slack_frac"] = float(np.mean([r[cd]["HDI-PEL"]["l1"] == 0 for r in good]))
        res["_"] = dict(errors=len(rows) - len(good), cens=float(np.mean([r["cens"] for r in good])))
        out[f"tol_{setting}_{d}"] = res
        print(f"Tolerance {setting} d={d} errors={res['_']['errors']} cens={res['_']['cens']:.3f}")
        for m, s in res.items():
            if m == "_":
                continue
            print(f"  {m:10s} R={s['R']} bias {s['bias']:+.3f} RMSE {s['rmse']:.3f} CP {s['cp']:.3f} width {s['width']:.3f}"
                  f" l1 {s['l1']:.3f} maxw {s['maxw']:.2f} " + (f"nonconv {s.get('nonconv')} nviol {s.get('nviol'):.1f} slack {s.get('slack_frac'):.2f}" if 'nonconv' in s else ""))
        for cd in (0.5, 1.0):
            print(f"   RMSE change HDI {cd}: {100*(res[f'HDI {cd}']['rmse']/res['Unweighted']['rmse']-1):+.1f}%")
json.dump(out, open("results/sim_summary.json", "w"), indent=1, default=float)
