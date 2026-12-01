# Code for "Relaxed Balancing with Hellinger-Penalised Empirical Likelihood for RMST with High-Dimensional Covariates"

Pure Python 3 (NumPy, SciPy, pandas, joblib). No survival or lasso packages are needed.

| File | Purpose |
|---|---|
| `hdipel.py` | Library: lasso Cox (Breslow) and lasso logistic models fitted by FISTA with CV; doubly robust RMST score, eq. (4); Cox-type balancing function, eqs. (5)–(6); Hellinger weight map and dual (Proposition 2); chi-square (C-EL) weights; Algorithm 1 |
| `simdgp.py` | Data-generating processes of Scenarios 1–5 and the tolerance study; true values τ₀ (Gauss–Hermite and Monte Carlo); censoring constants c_C → `results/truth.json` |
| `simrun.py` | One simulation replication (all three estimators) |
| `run_sims.py` | `python3 run_sims.py main` → Table 1 (5 × 300 reps); `python3 run_sims.py tol` → Table S1 (4 × 500 reps) |
| `summarise_sims.py`, `paired.py`, `make_tables.py` | Bias / RMSE / CP with Monte Carlo SEs, paired HDI-PEL vs C-EL comparison, LaTeX rows |
| `metabric_prep.py` | Builds the METABRIC analysis set from the cBioPortal data-hub files (`data_clinical_patient.txt`, `data_clinical_sample.txt`, `data_mrna_illumina_microarray.txt`, study `brca_metabric`) |
| `metabric_analysis.py` | Section 6 / S9: 10 fold-assignment splits, median aggregation, c_δ ∈ {0.5, 1.0}, diagnostics |
| `strip_blue.py` | Removes the blue revision markup: `python3 strip_blue.py in_blue.tex out.tex` |
| `validate.py` | Checks: dual weights vs direct SLSQP primal solve; consistency of the DR score with large n |
| `results/` | Summaries produced by the scripts (`truth.json`, `sim_summary.json/.txt`, `metabric_summary.json`, table rows) |

## Reproduce

```bash
python3 simdgp.py                       # true values and c_C   (~20 s)
python3 run_sims.py main                # Table 1               (~1 h on 2 cores)
python3 run_sims.py tol                 # Table S1              (~12 min on 2 cores)
python3 summarise_sims.py; python3 paired.py; python3 make_tables.py
# METABRIC: download the three files from
#   https://media.githubusercontent.com/media/cBioPortal/datahub/master/public/brca_metabric/<file>
python3 metabric_prep.py /path/to/data  # n = 1904, d = 1000
python3 metabric_analysis.py            # Table 2               (~2 min)
python3 validate.py
```

Seeds are fixed in the scripts; the simulation replication r of scenario s uses seed 10000·s + r.
