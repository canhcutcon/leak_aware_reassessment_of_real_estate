"""A1 — Verify tab:cluster_stability (85/82/90%) — SNCS-D-26-00878.

Proposed reproducible definition (todo 08/07):
  median Transaction Price per Project Name per quarter
  -> cluster by thresholds ($3K / $6K)
  -> transition matrix between consecutive quarters (weighted by project count).

Decision rule: diagonal >= ~80% -> KEEP table + add 2-sentence method description
to 3.4.4; otherwise DELETE the Cluster Stability subsection.
"""
import numpy as np
import pandas as pd

SEED = 42

def parse_date(x):
    s = str(x).strip()
    if not s or s.lower() == "nan":
        return pd.NaT
    return pd.to_datetime(s, errors="coerce", dayfirst=True)

df = pd.read_csv("rent_transactions_enriched.csv", low_memory=False)
print(f"rows total: {len(df)}")

df["price"] = pd.to_numeric(df["Transaction Price"], errors="coerce")
df = df[df["price"] > 0].copy()
lo, hi = df["price"].quantile([0.005, 0.995])
df = df[(df["price"] >= lo) & (df["price"] <= hi)].copy()
print(f"after price filter [0.5%,99.5%]: {len(df)}  (paper: 61,346)")

df["_d"] = df["Transaction Date"].apply(parse_date)
df.loc[df["_d"] < "2018-01-01", "_d"] = pd.NaT  # implausible (1925 typos)
dated = df[df["_d"].notna()].copy()
print(f"dated rows: {len(dated)}")

dated["q"] = dated["_d"].dt.to_period("Q")

def cluster_of(p):
    if p < 3000: return "Low"
    if p <= 6000: return "Medium"
    return "High"

ORDER = ["Low", "Medium", "High"]

def transition_matrix(min_n):
    g = dated.groupby(["Project Name", "q"])["price"].agg(["median", "size"]).reset_index()
    g = g[g["size"] >= min_n]
    g["cl"] = g["median"].map(cluster_of)
    piv = g.pivot_table(index="Project Name", columns="q", values="cl", aggfunc="first")
    quarters = sorted(piv.columns)
    counts = pd.DataFrame(0, index=ORDER, columns=ORDER, dtype=float)
    for a, b in zip(quarters[:-1], quarters[1:]):
        sub = piv[[a, b]].dropna()
        for fr in ORDER:
            for to in ORDER:
                counts.loc[fr, to] += ((sub[a] == fr) & (sub[b] == to)).sum()
    probs = counts.div(counts.sum(axis=1), axis=0)
    return counts, probs

for min_n in (1, 3):
    counts, probs = transition_matrix(min_n)
    print(f"\n=== min transactions per project-quarter = {min_n} ===")
    print("transition counts (projects, summed over consecutive quarter pairs):")
    print(counts.astype(int))
    print("transition probabilities:")
    print(probs.round(3))
    diag = {c: probs.loc[c, c] for c in ORDER}
    print("stability (diagonal): " + ", ".join(f"{k}={v:.1%}" for k, v in diag.items()))
    print(f"paper claims: Low=85%, Medium=82%, High=90%")
    verdict = "KEEP (diagonal >= ~80%)" if min(diag.values()) >= 0.78 else "DELETE subsection"
    print(f"verdict at min_n={min_n}: {verdict}")
