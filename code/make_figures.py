"""
Figures of the article (static PNG, 300 dpi, light background).
Palette: categorical slots 1-3 of the validated reference palette (all-pairs safe),
plus neutral ink for observations and neutral gray for the TUEP path; line style and
markers duplicate identity for print / CVD readers.

Usage: python make_figures.py <pipeline_out> <arima_out> <outdir>
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p1, ar_dir, outdir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
outdir.mkdir(parents=True, exist_ok=True)

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
C = {"LR": "#2a78d6", "ANN": "#eb6834", "ARIMA": "#1baf7a", "TUEP": "#8a8984"}
LS = {"LR": "-", "ANN": "--", "ARIMA": "-.", "TUEP": ":"}
MK = {"LR": "o", "ANN": "s", "ARIMA": "^", "TUEP": None}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "figure.facecolor": SURF, "axes.facecolor": SURF,
})

fit = pd.read_csv(p1 / "insample_fit_1975_2022.csv")
fut = pd.read_csv(p1 / "forecast_2023_2035.csv")
ho = pd.read_csv(p1 / "holdout_2013_2022.csv")
ar = pd.read_csv(ar_dir / "arima_future_2023_2035.csv")
arho = pd.read_csv(ar_dir / "arima_holdout_2013_2022.csv")
tuep = pd.read_csv(p1 / "tuep_plan_path.csv", index_col=0).iloc[:, 0]
OFF_EP = {2023: 331.1489, 2024: 354.5702, 2025: 362.992}
OFF_EC = {2023: 289.3717, 2024: 308.6739}
T = 1e6  # MWh -> TWh


def observed(ax, model, extra, x0=2005):
    h = fit[(fit.model == model) & (fit.method == "LR") & (fit.year >= x0)]
    ax.plot(h.year, h.actual_MWh / T, color=INK, lw=2, label="Observed 1975–2022")
    ax.plot(list(extra), np.array(list(extra.values())), color=INK, lw=0, marker="D", ms=6,
            markerfacecolor=SURF, markeredgewidth=1.6, label="Official 2023–2025")


def forecasts(ax, model, arima_target):
    a = ar[ar.target == arima_target]
    ax.fill_between(a.year, a.lo95_MWh / T, a.hi95_MWh / T, color=C["ARIMA"], alpha=0.13, lw=0,
                    label="ARIMA 95% PI")
    ax.plot(a.year, a.arima_MWh / T, color=C["ARIMA"], ls=LS["ARIMA"], lw=2, marker=MK["ARIMA"], ms=4,
            label="ARIMA")
    for m in ("LR", "ANN"):
        f = fut[(fut.model == model) & (fut.method == m)]
        ax.plot(f.year, f.pred_MWh / T, color=C[m], ls=LS[m], lw=2, marker=MK[m], ms=4, label=m)
    ax.axvline(2022.5, color=INK2, lw=0.8, ls=(0, (2, 3)))
    ax.text(2022.7, 0.985, "forecast →", transform=ax.get_xaxis_transform(), va="top", fontsize=8, color=INK2)


# ---- Figure A: gross production
fig, ax = plt.subplots(figsize=(7.2, 4.2))
observed(ax, "M1", OFF_EP)
forecasts(ax, "M1", "GrossProduction")
ax.plot(tuep.index, tuep.values, color=C["TUEP"], ls=LS["TUEP"], lw=2, label="TUEP plan path")
ax.set_xlabel("Year"); ax.set_ylabel("Gross electricity production (TWh)")
ax.set_xlim(2004.5, 2035.5)
ax.legend(loc="upper left", fontsize=8.5, ncol=2)
fig.tight_layout(); fig.savefig(outdir / "fig_EP_forecast.png", dpi=300); plt.close(fig)

# ---- Figure B: net consumption, two panels (Model 2, Model 3)
fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
for ax, mdl, ttl in zip(axs, ["M2", "M3"], ["(a) Model #2: EC from EP data", "(b) Model #3: EC from EC data"]):
    observed(ax, mdl, OFF_EC)
    forecasts(ax, mdl, "NetConsumption")
    ax.set_title(ttl, fontsize=10, loc="left", color=INK)
    ax.set_xlabel("Year"); ax.set_xlim(2004.5, 2035.5)
axs[0].set_ylabel("Net electricity consumption (TWh)")
axs[0].legend(loc="upper left", fontsize=8.5)
fig.tight_layout(); fig.savefig(outdir / "fig_EC_forecast.png", dpi=300); plt.close(fig)

# ---- Figure C: hold-out 2013-2022 absolute percentage error, all methods, small multiples
fig, axs = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
for ax, mdl, tgt, ttl in zip(axs, ["M1", "M2", "M3"], ["GrossProduction", "NetConsumption", "NetConsumption"],
                             ["(a) Model #1 (EP)", "(b) Model #2 (EC)", "(c) Model #3 (EC)"]):
    for m in ("LR", "ANN"):
        h = ho[(ho.model == mdl) & (ho.method == m)]
        ape = np.abs(h.pred_MWh - h.actual_MWh) / h.actual_MWh * 100
        ax.plot(h.year, ape, color=C[m], ls=LS[m], lw=2, marker=MK[m], ms=4, label=m)
    a = arho[arho.target == tgt]
    ax.plot(a.year, a["APE_%"], color=C["ARIMA"], ls=LS["ARIMA"], lw=2, marker=MK["ARIMA"], ms=4, label="ARIMA")
    ax.set_title(ttl, fontsize=10, loc="left", color=INK); ax.set_xlabel("Year")
    ax.set_xticks([2013, 2016, 2019, 2022])
axs[0].set_ylabel("Absolute percentage error (%)")
axs[0].legend(loc="upper left", fontsize=8.5)
fig.tight_layout(); fig.savefig(outdir / "fig_holdout_APE.png", dpi=300); plt.close(fig)
print("figures written to", outdir)
