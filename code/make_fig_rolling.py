"""Rolling-origin MAPE by horizon (Fig. 6). Usage: python make_fig_rolling.py <ext_out> <figs_dir>"""
import sys
from pathlib import Path
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ext, figs = Path(sys.argv[1]), Path(sys.argv[2])
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
C = {"LR": "#2a78d6", "ANN": "#eb6834", "ARIMA": "#1baf7a", "Naive drift": "#8a8984"}
LS = {"LR": "-", "ANN": "--", "ARIMA": "-.", "Naive drift": ":"}
MK = {"LR": "o", "ANN": "s", "ARIMA": "^", "Naive drift": "D"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
b = pd.read_csv(ext / "rolling_origin_by_h.csv")
panels = [("EP", "M1", "(a) Gross production: Model #1"), ("EC", "M2", "(b) Net consumption: Model #2"),
          ("EC", "M3", "(c) Net consumption: Model #3")]
fig, axs = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
hs = [str(h) for h in range(1, 8)]
for ax, (t, m, ttl) in zip(axs, panels):
    for meth in ("LR", "ANN"):
        if m == "M3" and meth == "LR":
            continue  # identity: zero error
        r = b[(b.target == t) & (b.model == m) & (b.method == meth)][hs].values.ravel()
        ax.plot(range(1, 8), r, color=C[meth], ls=LS[meth], marker=MK[meth], ms=4, lw=2, label=meth)
    for meth in ("ARIMA", "Naive drift"):
        r = b[(b.target == t) & (b.method == meth)][hs].values.ravel()
        ax.plot(range(1, 8), r, color=C[meth], ls=LS[meth], marker=MK[meth], ms=4, lw=2, label=meth)
    ax.set_title(ttl, fontsize=10, loc="left", color=INK); ax.set_xlabel("Forecast horizon (years)")
    ax.set_xticks(range(1, 8))
axs[0].set_ylabel("Mean absolute percentage error (%)")
axs[0].legend(loc="upper left", fontsize=8.5)
fig.tight_layout(); fig.savefig(figs / "fig_rolling_origin.png", dpi=300)
print("ok")
