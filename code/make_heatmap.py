"""Correlation heatmap of the dataset (lower triangle, Pearson r) and the minimum correlation of the
trend inputs with the two targets. Usage: python make_heatmap.py <dataset.csv> <figdir> <heat.json>"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

df = pd.read_csv(sys.argv[1]).set_index("Years")
figdir = Path(sys.argv[2]); figdir.mkdir(parents=True, exist_ok=True)
EP, EC = "Gross Production (MWh)", "Net Consumption (MWh)"
cols = (["Installed Power (MW)"] + [c for c in df.columns if c.startswith("EG- ")] + [c for c in df.columns if c.startswith("EC- ")]
        + ["Population", "GDP", "Import", "Export", EP, EC])
short = {"Installed Power (MW)": "Installed power", EP: "Gross production", EC: "Net consumption"}
lab = [short.get(c, c.replace(" (MWh)", "").replace("EG- ", "EG ").replace("EC- ", "EC ")) for c in cols]
Cm = df[cols].corr().values; n = len(cols)
# trend inputs: capacity, consumer groups, population, GDP, trade
trend = ["Installed Power (MW)"] + [c for c in cols if c.startswith("EC- ")] + ["Population", "GDP", "Import", "Export"]
cr = df[cols].corr()
min_r = float(min(cr.loc[trend, [EP, EC]].min()))

INK = "#0b0b0b"
fig, ax = plt.subplots(figsize=(6.3, 6.0))
M = np.where(np.tril(np.ones((n, n)), -1) == 1, Cm, np.nan)[1:, :-1]   # drop the empty first row and last column
im = ax.imshow(M, cmap="RdBu_r", norm=TwoSlopeNorm(0, -1, 1))
for i in range(n - 1):
    for j in range(i + 1):
        v = M[i, j]; s = "1.0" if v >= 0.995 else (f"{v:.2f}".replace("0.", ".").replace("-", "−"))
        ax.text(j, i, s, ha="center", va="center", fontsize=6, color="white" if abs(v) > 0.6 else INK)
ax.set_xticks(range(n - 1)); ax.set_yticks(range(n - 1))
ax.set_xticklabels(lab[:-1], rotation=55, ha="right", fontsize=7); ax.set_yticklabels(lab[1:], fontsize=7)
for sp in ax.spines.values(): sp.set_visible(False)
ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label("Pearson r", fontsize=8); cb.ax.tick_params(labelsize=7)
fig.tight_layout(); fig.savefig(figdir / "fig_heatmap.png", dpi=300); plt.close(fig)
json.dump({"min_r_target": min_r}, open(sys.argv[3], "w")); print("min_r_target", round(min_r, 3))
