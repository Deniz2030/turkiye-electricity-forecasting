"""Correlation heatmaps of the three prediction models (inputs and target, Pearson r, lower triangle with diagonal)
and the minimum correlation of the trend inputs with the two targets.
Usage: python make_heatmap.py <dataset.csv> <figdir> <heat.json>   (writes fig_heatmap.png and fig_heatmap.pdf)"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

df = pd.read_csv(sys.argv[1]).set_index("Years")
figdir = Path(sys.argv[2]); figdir.mkdir(parents=True, exist_ok=True)
EP, EC = "Gross Production (MWh)", "Net Consumption (MWh)"
ECG = ["EC- Residential incl. Village (MWh)", "EC- Commerce and Public Services (MWh)", "EC- Industry (MWh)",
       "EC- Agricultural Activities (MWh)", "EC- Lighting (MWh)"]
SH = ["EGNaturalGasRatio", "EGHydroelectricEnergyRatio", "EGCoalRatio", "EGPetrolRatio", "EGRenewableRatio"]

# number reported in the text: weakest correlation of the trend inputs with the two targets
trend = ["Installed Power (MW)"] + ECG + ["Population", "GDP", "Import", "Export"]
cr = df[trend + [EP, EC]].corr()
min_r = float(min(cr.loc[trend, [EP, EC]].min()))

LAB = {"Installed Power (MW)": "Installed power (d$_{1}$)", "EGNaturalGasRatio": "Natural gas share (d$_{2}$/Σd)",
       "EGHydroelectricEnergyRatio": "Hydro share (d$_{3}$/Σd)", "EGCoalRatio": "Coal share (d$_{4}$/Σd)",
       "EGPetrolRatio": "Liquid fuel share (d$_{5}$/Σd)", "EGRenewableRatio": "Renewable share (d$_{6}$/Σd)",
       ECG[0]: "Residential (d$_{7}$)", ECG[1]: "Commerce, public (d$_{8}$)", ECG[2]: "Industry (d$_{9}$)",
       ECG[3]: "Agriculture (d$_{10}$)", ECG[4]: "Lighting (d$_{11}$)", "Population": "Population (d$_{12}$)",
       "GDP": "GDP (d$_{13}$)", "Import": "Imports (d$_{14}$)", "Export": "Exports (d$_{15}$)",
       EP: "Gross production (d$_{16}$)", EC: "Net consumption (d$_{17}$)"}
MODELS = [("(a) Model #1 (forecasting gross production)", ["Installed Power (MW)", "Population"] + SH + ["GDP", "Import", "Export"], EP),
          ("(b) Model #2 (forecasting net consumption)", [EP, "Population"] + SH + ["GDP", "Import", "Export"], EC),
          ("(c) Model #3 (forecasting net consumption)", ["GDP", "Population"] + ECG, EC)]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7})
INK = "#0b0b0b"
fig = plt.figure(figsize=(7.2, 7.2))
pos = [[0.215, 0.555, 0.30, 0.30], [0.69, 0.555, 0.30, 0.30], [0.215, 0.165, 0.218, 0.218]]
norm = TwoSlopeNorm(0, -1, 1)
for (title, inp, tgt), p in zip(MODELS, pos):
    cols = inp + [tgt]; n = len(cols)
    Cm = df[cols].corr().values
    M = np.where(np.tril(np.ones((n, n))) == 1, Cm, np.nan)
    ax = fig.add_axes(p)
    im = ax.imshow(M, cmap="RdBu_r", norm=norm)
    for i in range(n):
        for j in range(i + 1):
            v = M[i, j]
            s = "1" if i == j else ("1.0" if v >= 0.995 else f"{v:.2f}".replace("0.", ".").replace("-", "−"))
            ax.text(j, i, s, ha="center", va="center", fontsize=5.2, color="white" if abs(v) > 0.6 else INK,
                    fontweight="bold" if i == n - 1 and j < n - 1 else "normal")
    labs = [LAB[c] for c in cols]
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(labs, rotation=55, ha="right", fontsize=6.3); ax.set_yticklabels(labs, fontsize=6.3)
    ax.get_yticklabels()[-1].set_fontweight("bold"); ax.get_xticklabels()[-1].set_fontweight("bold")
    ax.add_patch(plt.Rectangle((-0.5, n - 1.5), n, 1, fill=False, ec=INK, lw=0.9))   # target row
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(title, fontsize=8, loc="left", x=-0.02 if p[0] < 0.5 else -0.02, pad=4)
cax = fig.add_axes([0.70, 0.22, 0.018, 0.16])
cb = fig.colorbar(im, cax=cax); cb.set_label("Pearson r", fontsize=7); cb.ax.tick_params(labelsize=6.5)
fig.text(0.70, 0.135, "Σd = d$_{2}$ + … + d$_{6}$ (total generation).\nBold, boxed row: correlation of each\ninput with the target of the model.",
         fontsize=6.5, va="bottom", ha="left", color=INK)
fig.savefig(figdir / "fig_heatmap.png", dpi=600, bbox_inches="tight", pad_inches=0.04); fig.savefig(figdir / "fig_heatmap.pdf", bbox_inches="tight", pad_inches=0.04); plt.close(fig)
json.dump({"min_r_target": min_r}, open(sys.argv[3], "w")); print("min_r_target", round(min_r, 3))
