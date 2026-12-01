"""paired.py -- paired Monte Carlo comparison of HDI-PEL and C-EL (difference in MSE)."""
import pickle, json, numpy as np
tr = json.load(open("results/truth.json"))
for sc in range(1, 6):
    rows = pickle.load(open(f"results/main_s{sc}.pkl", "rb"))
    t0 = tr[str(sc)]["tau_gh"]
    eh = np.array([r[0.5]["HDI-PEL"]["est"] for r in rows]) - t0
    ec = np.array([r[0.5]["C-EL"]["est"] for r in rows]) - t0
    e0 = np.array([r[0.5]["DR-Lasso"]["est"] for r in rows]) - t0
    dd = eh ** 2 - ec ** 2
    print(f"S{sc}: MSE(HDI)-MSE(C-EL) = {dd.mean():+.4f} (paired MC SE {dd.std(ddof=1)/np.sqrt(len(dd)):.4f});"
          f" corr(HDI,C-EL)={np.corrcoef(eh,ec)[0,1]:.3f}; HDI-C-EL estimate diff mean {np.mean(eh-ec):+.3f}"
          f"; MSE(HDI)-MSE(DR) = {np.mean(eh**2-e0**2):+.4f} ({np.std(eh**2-e0**2,ddof=1)/np.sqrt(len(dd)):.4f})")
