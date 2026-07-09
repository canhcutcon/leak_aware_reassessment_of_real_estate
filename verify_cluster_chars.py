"""A2 — Recompute tab:cluster_characteristics from the canonical CSV.

Recomputable: cluster size, mean price, avg floor area, avg bedrooms.
NOT in this CSV: property age, premium district, near MRT (came from OneMap enrichment).
"""
import pandas as pd

df = pd.read_csv("rent_transactions_enriched.csv", low_memory=False)
df["price"] = pd.to_numeric(df["Transaction Price"], errors="coerce")
df = df[df["price"] > 0]
lo, hi = df["price"].quantile([0.005, 0.995])
df = df[(df["price"] >= lo) & (df["price"] <= hi)].copy()
n = len(df)
print(f"filtered N = {n}  (paper: 61,346)")

def cluster_of(p):
    if p < 3000: return "Low"
    if p <= 6000: return "Medium"
    return "High"

df["cl"] = df["price"].map(cluster_of)
df["floorArea_n"] = pd.to_numeric(df["floorArea"], errors="coerce")
df["bedrooms_n"] = pd.to_numeric(df["bedrooms"], errors="coerce")

paper = {
    "Low":    dict(size=17724, pct=28.9, mean=1859, area=38,  beds=1.5),
    "Medium": dict(size=33049, pct=53.9, mean=4117, area=76,  beds=2.5),
    "High":   dict(size=10573, pct=17.2, mean=9438, area=164, beds=3.2),
}

for cl in ["Low", "Medium", "High"]:
    s = df[df["cl"] == cl]
    p = paper[cl]
    print(f"\n{cl}:")
    print(f"  size       recomputed {len(s):>6} ({len(s)/n:.1%})   paper {p['size']} ({p['pct']}%)")
    print(f"  mean price recomputed {s['price'].mean():>8.0f}   paper {p['mean']}")
    print(f"  floor area recomputed {s['floorArea_n'].mean():>8.1f} sqm (n={s['floorArea_n'].notna().sum()})   paper {p['area']}")
    print(f"  bedrooms   recomputed {s['bedrooms_n'].mean():>8.2f} (n={s['bedrooms_n'].notna().sum()})   paper {p['beds']}")

missing = [c for c in ["age", "mrt", "premium"] if not any(c in col.lower() for col in df.columns)]
print(f"\ncolumns absent from CSV (cannot recompute): {missing}")
print("-> rows 'Avg. property age', 'Premium district (%)', 'Near MRT (%)' not verifiable from canonical CSV")
