"""A4 — Recompute tab:dataset_statistics (Table 1) on the canonical CSV.

Reports both the full N=61,984 file and the 61,346 price-filtered set so the
caption can state exactly which set the statistics describe.
"""
import pandas as pd

df = pd.read_csv("rent_transactions_enriched.csv", low_memory=False)
df["price"] = pd.to_numeric(df["Transaction Price"], errors="coerce")

def report(d, label):
    print(f"\n=== {label} (N={len(d)}) ===")
    p = d["price"].dropna()
    print(f"price: mean {p.mean():,.0f} | median {p.median():,.0f} | SD {p.std():,.0f} | min {p.min():,.0f} | max {p.max():,.0f}")
    print("paper Table 1: mean 4,250 | median 3,800 | SD 2,150 | range 800–35,000")
    vc = d["Property Type"].value_counts(dropna=False)
    print("property type distribution:")
    for k, v in vc.items():
        print(f"  {k}: {v} ({v/len(d):.1%})")
    print("paper: Condominium 41,413 (66.8%) | HDB 17,168 (27.7%) | Landed 2,541 (4.1%) | Others 862 (1.4%)")
    print(f"districts: {d['district'].nunique()} (paper: 28)")

report(df, "full file")
dpos = df[df["price"] > 0]
lo, hi = dpos["price"].quantile([0.005, 0.995])
report(dpos[(dpos["price"] >= lo) & (dpos["price"] <= hi)], "price-filtered [0.5%,99.5%]")
