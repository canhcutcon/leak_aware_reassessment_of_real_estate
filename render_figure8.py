"""Regenerate Figure 8 (scatter_plot_v3_presentation.png) from real data,
with cluster percentages matching the corrected caption (recomputed on run)."""
import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "../SN_Computer_Science_2026/Figure/scatter_plot_v3_presentation.png"
SQM = 0.092903

df = pd.read_csv("rent_transactions_enriched.csv", low_memory=False)
p = pd.to_numeric(df["Transaction Price"], errors="coerce")
fa = pd.to_numeric(df["floorArea"], errors="coerce")
df["_p"], df["_fa"] = p, fa
d = df[(p > 0)].copy()
lo, hi = d["_p"].quantile([0.005, 0.995])
d = d[(d["_p"] >= lo) & (d["_p"] <= hi)]
d = d[d["_fa"].notna() & (d["_fa"] > 0)].copy()
d["area_sqm"] = d["_fa"] * SQM

def band(x): return "Low" if x < 3000 else ("Medium" if x <= 6000 else "High")
d["seg"] = d["_p"].apply(band)

# percentages over the full filtered set (matches caption basis)
full = df[(p > 0)].copy(); full = full[(full["_p"] >= lo) & (full["_p"] <= hi)]
full["seg"] = full["_p"].apply(band)
tot = len(full)
pct = {s: 100*len(full[full.seg == s])/tot for s in ["Low","Medium","High"]}

colors = {"Low": "#2E86C1", "Medium": "#28B463", "High": "#E67E22"}
fig, ax = plt.subplots(figsize=(10, 6.5))
for s in ["Low","Medium","High"]:
    g = d[d.seg == s]
    ax.scatter(g["area_sqm"], g["_p"], s=6, alpha=0.25, c=colors[s],
               label=f"{s} ({pct[s]:.1f}%)", edgecolors="none")
ax.set_xlabel("Floor area (sqm)", fontsize=12)
ax.set_ylabel("Monthly rental price (SGD)", fontsize=12)
ax.set_title("Market heterogeneity: rental price vs floor area by price segment", fontsize=13)
ax.set_xlim(0, np.nanpercentile(d["area_sqm"], 99))
ax.set_ylim(0, np.nanpercentile(d["_p"], 99.5))
for thr in (3000, 6000):
    ax.axhline(thr, color="grey", ls="--", lw=0.8, alpha=0.6)
leg = ax.legend(title="Price cluster", fontsize=11, markerscale=3, framealpha=0.9)
ax.grid(True, alpha=0.2)
plt.tight_layout()
plt.savefig(OUT, dpi=150)
print("WROTE", OUT)
print("percentages:", {k: round(v,1) for k,v in pct.items()}, "tot", tot)
