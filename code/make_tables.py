"""make_tables.py -- LaTeX rows of Table 1 and Table S1 from results/sim_summary.json."""
import json
S = json.load(open("results/sim_summary.json"))
names = {1: "1: Poor overlap", 2: "2: Heavy censoring", 3: "3: Non-linear interaction",
         4: "4: Misspecified $\\hat\\pi$", 5: "5: Misspecified $\\hat\\mu$"}
f = lambda x: f"${x:.3f}$" if x < 0 else f"{x:.3f}"
lines = []
for sc in range(1, 6):
    for j, m in enumerate(("DR-Lasso", "C-EL", "HDI-PEL")):
        s = S[f"S{sc}"][m]
        lab = names[sc] if j == 0 else ""
        lines.append(f"{lab} & {m} & {f(s['bias'])} ({s['bias_se']:.3f}) & {s['rmse']:.3f} ({s['rmse_se']:.3f}) & "
                     f"{s['cp']:.2f} ({s['cp_se']:.3f}) \\\\")
    if sc < 5:
        lines.append("\\addlinespace")
open("results/table1_rows.tex", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
lines = []
for d in (100, 400):
    for j, (m, lab) in enumerate((("Unweighted", "Unweighted"), ("HDI 0.5", "HDI-PEL, $c_\\delta=0.5$"),
                                  ("HDI 1.0", "HDI-PEL, $c_\\delta=1.0$"))):
        row = [str(d) if j == 0 else "", lab]
        for st in ("A", "B"):
            key = f"tol_{st}_{d}"
            if key not in S:
                row += ["--"] * 4; continue
            s = S[key][m]
            row += [f(s["bias"]), f"{s['rmse']:.3f}", f"{s['cp']:.3f}", f"{s['width']:.3f}"]
        lines.append(" & ".join(row) + " \\\\")
    if d == 100:
        lines.append("\\addlinespace")
open("results/tableS1_rows.tex", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
