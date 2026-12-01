"""
metabric_prep.py -- build the METABRIC analysis set from the public cBioPortal files
(study brca_metabric; files data_clinical_patient.txt, data_clinical_sample.txt,
data_mrna_illumina_microarray.txt from the cBioPortal datahub).
Output: results/metabric.npz with X (standardised top-1000-variance genes), T (years),
Delta (death), D (hormone therapy), gene names, ER status.
"""
import sys, numpy as np, pandas as pd

DATA = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/data"
pat = pd.read_csv(f"{DATA}/data_clinical_patient.txt", sep="\t", comment="#")
smp = pd.read_csv(f"{DATA}/data_clinical_sample.txt", sep="\t", comment="#")
expr = pd.read_csv(f"{DATA}/data_mrna_illumina_microarray.txt", sep="\t")
expr = expr.drop(columns=["Entrez_Gene_Id"]).dropna(subset=["Hugo_Symbol"])
expr = expr.groupby("Hugo_Symbol").mean()               # average duplicated symbols
expr = expr.T                                           # samples x genes
print("expression:", expr.shape)

df = pat.merge(smp[["PATIENT_ID", "SAMPLE_ID", "ER_STATUS"]], on="PATIENT_ID")
df = df[df.SAMPLE_ID.isin(expr.index)]
df = df.dropna(subset=["HORMONE_THERAPY", "OS_MONTHS", "OS_STATUS", "LYMPH_NODES_EXAMINED_POSITIVE"])
df = df[df.OS_MONTHS >= 0]
print("patients with expression and complete therapy, survival, nodal status:", len(df))

E = expr.loc[df.SAMPLE_ID]
E = E.loc[:, E.notna().all(axis=0)]                          # genes without missing values
v = E.var(axis=0)
top = v.sort_values(ascending=False).index[:1000]
X = E[top].values
X = (X - X.mean(0)) / X.std(0, ddof=1)
T = df.OS_MONTHS.values / 12.0
Delta = df.OS_STATUS.str.startswith("1").astype(float).values
D = (df.HORMONE_THERAPY == "YES").astype(float).values
er = df.ER_STATUS.values.astype(str)
print("n =", len(T), " treated =", int(D.sum()), f"({100*D.mean():.1f}%)",
      " deaths within 10y =", int(np.sum((Delta > 0) & (T <= 10))),
      " deaths total =", int(Delta.sum()), " genes =", X.shape[1])
print("follow-up >= 10y or event before:", np.mean((T >= 10) | (Delta > 0)).round(3))
print("ER+ among treated with recorded status:",
      np.mean(er[(D == 1) & np.isin(er, ["Positive", "Negative"])] == "Positive").round(3))
np.savez_compressed("results/metabric.npz", X=X, T=T, Delta=Delta, D=D, genes=np.array(top), er=er,
                    ids=df.PATIENT_ID.values)
