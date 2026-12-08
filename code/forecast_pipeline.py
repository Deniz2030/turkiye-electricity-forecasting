"""
Reproducible pipeline (LR + ANN for Models #1-#3).

Model #1  EP -> EP : [Installed Power, Population, 5 generation-share ratios, GDP, Import, Export] -> Gross Production
Model #2  EP -> EC : [Gross Production, Population, 5 ratios, GDP, Import, Export]               -> Net Consumption
Model #3  EC -> EC : [GDP, Population, 7 sectoral consumptions]                                  -> Net Consumption
(input sets and ANN architectures are those of the thesis scripts)

Corrections with respect to the thesis scripts
 1. chronological split: train 1975-2012, test 2013-2022 (no random shuffling)
 2. ANN inputs and target min-max scaled on the training period; 10 seeds, mean reported
 3. final models refitted on 1975-2022 before forecasting 2023-2035
 4. complete ex-ante scenario (information available at end-2022), no input frozen at 2022:
      installed power, gross production, generation by source -> TUEP (2022) anchors 2025/2030/2035,
        linear interpolation from the 2022 observation
      population, GDP, import, export, sectoral consumption -> 2012-2022 compound annual growth
 5. ex-post check 2023-2025 against official statistics (+ partial-information re-run)

Usage: python forecast_pipeline.py <data.csv> <outdir> [n_seeds]
"""
import os, sys, json, warnings
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))
from lr_scaled import ScaledLR as LinearRegression
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

data_csv, outdir = Path(sys.argv[1]), Path(sys.argv[2])
N_SEEDS = int(sys.argv[3]) if len(sys.argv) > 3 else 10
outdir.mkdir(parents=True, exist_ok=True)

df = pd.read_excel(data_csv) if data_csv.suffix == ".xlsx" else pd.read_csv(data_csv)
df = df.rename(columns={"EU- Natural Gas (MWh)": "EG- Natural Gas (MWh)"}).astype(float)
df["Years"] = df["Years"].astype(int)
df = df.set_index("Years")

RATIOS = ["EGNaturalGasRatio", "EGHydroelectricEnergyRatio", "EGCoalRatio", "EGPetrolRatio", "EGRenewableRatio"]
SECT = [c for c in df.columns if c.startswith("EC- ")]  # consumer-group columns
EP, EC = "Gross Production (MWh)", "Net Consumption (MWh)"

MODELS = {
    "M1": dict(X=["Installed Power (MW)", "Population"] + RATIOS + ["GDP", "Import", "Export"], y=EP,
               acts=["relu", "linear", "linear", "relu", "linear"], epochs=255, batch=16),
    "M2": dict(X=[EP, "Population"] + RATIOS + ["GDP", "Import", "Export"], y=EC,
               acts=["linear"] * 5, epochs=100, batch=32),
    "M3": dict(X=["GDP", "Population"] + SECT, y=EC,
               acts=["relu"] * 5, epochs=180, batch=8),
}
UNITS = [256, 128, 64, 32, 16]

# full-precision ratios (the CSV stores them rounded to two decimals)
src_cols = {"EGNaturalGasRatio": "EG- Natural Gas (MWh)", "EGHydroelectricEnergyRatio": "EG- Hydroelectric Energy (MWh)",
            "EGCoalRatio": "EG- Coal and Derivatives (MWh)", "EGPetrolRatio": "EG- Liquid Fuel (MWh)",
            "EGRenewableRatio": "EG- Renewable Energy and Waste (MWh)"}
for r, c in src_cols.items():
    df[r] = df[c] / df[EP]

TRAIN_END, LAST = 2012, 2022
FIRST = int(df.index.min())
FUT = np.arange(2023, 2036)


# ---------------------------------------------------------------- scenario 2023-2035
def interp_path(v2022, anchors):
    """linear interpolation from the 2022 observation through {year: value} anchors"""
    xs = [2022] + sorted(anchors)
    ys = [v2022] + [anchors[k] for k in sorted(anchors)]
    return pd.Series(np.interp(FUT, xs, ys), index=FUT)


def cagr(col, y0=2012, y1=LAST):
    return (df.loc[y1, col] / df.loc[y0, col]) ** (1 / (y1 - y0)) - 1


def grow(col, g):
    return pd.Series(df.loc[LAST, col] * (1 + g) ** (FUT - LAST), index=FUT)


TUEP = {  # Türkiye National Energy Plan (2022), Annex 1; coal/gas split of thermal as in thesis Table 4
    "installed_MW": {2025: 116200, 2030: 149100, 2035: 189700},
    "gross_TWh": {2025: 380.2, 2030: 452.7, 2035: 507.7},
    "coal_TWh": {2025: 117.61, 2030: 120.48, 2035: 104.02},
    "gas_TWh": {2025: 78.75, 2030: 80.67, 2035: 69.64},
    "hydro_TWh": {2025: 81.9, 2030: 87.9, 2035: 87.9},
    "renew_TWh": {2025: 38.3 + 28.3 + 16.7, 2030: 53.7 + 52.2 + 20.5, 2035: 90.1 + 84.0 + 16.2},
    "nuclear_TWh": {2025: 18.6, 2030: 37.2, 2035: 55.8},
}
TUEP_PLAN_PATH = pd.Series(  # plan's own annual path (2020 base, linear between 5-year anchors), thesis Table 4
    np.interp(FUT, [2020, 2025, 2030, 2035], [306.7, 380.2, 452.7, 507.7]), index=FUT)

scen = pd.DataFrame(index=FUT)
scen["Installed Power (MW)"] = interp_path(df.loc[LAST, "Installed Power (MW)"], TUEP["installed_MW"])
scen[EP] = interp_path(df.loc[LAST, EP], {k: v * 1e6 for k, v in TUEP["gross_TWh"].items()})
gen = {
    "EGCoalRatio": interp_path(df.loc[LAST, src_cols["EGCoalRatio"]], {k: v * 1e6 for k, v in TUEP["coal_TWh"].items()}),
    "EGNaturalGasRatio": interp_path(df.loc[LAST, src_cols["EGNaturalGasRatio"]], {k: v * 1e6 for k, v in TUEP["gas_TWh"].items()}),
    "EGHydroelectricEnergyRatio": interp_path(df.loc[LAST, src_cols["EGHydroelectricEnergyRatio"]], {k: v * 1e6 for k, v in TUEP["hydro_TWh"].items()}),
    "EGRenewableRatio": interp_path(df.loc[LAST, src_cols["EGRenewableRatio"]], {k: v * 1e6 for k, v in TUEP["renew_TWh"].items()}),
    "EGPetrolRatio": pd.Series(df.loc[LAST, src_cols["EGPetrolRatio"]], index=FUT),
}
# shares are defined over non-nuclear generation (as in 1975-2022, where they sum to one);
# nuclear output is outside the models' experience and is not represented by the share inputs
non_nuclear = sum(gen.values())
for r, s in gen.items():
    scen[r] = s / non_nuclear
growth = {c: cagr(c) for c in ["Population", "Import", "Export"] + SECT}
for c, g in growth.items():
    scen[c] = grow(c, g)
# GDP: growth implied by TUEP (2022) primary energy consumption / primary energy intensity (Annex 1, Fig. 4-5):
# GDP_t = PEC_t / intensity_t -> 2020-25: 6.08 %/yr, 2025-30: 5.05 %/yr, 2030-35: 4.63 %/yr
TUEP_GDP_RATE = {**{y: 0.0608 for y in range(2023, 2026)}, **{y: 0.0505 for y in range(2026, 2031)},
                 **{y: 0.0463 for y in range(2031, 2036)}}
g_path, v = [], df.loc[LAST, "GDP"]
for yr in FUT:
    v = v * (1 + TUEP_GDP_RATE[int(yr)])
    g_path.append(v)
scen["GDP"] = pd.Series(g_path, index=FUT)
growth["GDP_TUEP_rates"] = TUEP_GDP_RATE
scen.to_csv(outdir / "scenario_2023_2035.csv")

# partial-information scenario: replace inputs whose 2023-2025 outcome is officially known
ACTUAL_INPUTS = {
    "Installed Power (MW)": {2023: 106668, 2024: 115382, 2025: 122519},
    "Population": {2023: 85325965, 2024: 85518661, 2025: 85878556},  # World Bank WDI SP.POP.TOTL
    EP: {2023: 331148.9e3, 2024: 354570.2e3, 2025: 362992e3},
}
scen_known = scen.copy()
for c, d in ACTUAL_INPUTS.items():
    for yr, v in d.items():
        scen_known.loc[yr, c] = v

ACTUAL = pd.DataFrame({"EP": {2023: 331148.9e3, 2024: 354570.2e3, 2025: 362992e3},
                       "EC": {2023: 289371.7e3, 2024: 308673.9e3, 2025: np.nan}})


# ---------------------------------------------------------------- learners
def fit_lr(X, y):
    return LinearRegression().fit(X, y)


def fit_ann(X, y, spec, seed):
    import tensorflow as tf
    from keras.models import Sequential
    from keras.layers import Dense, Input
    tf.keras.utils.set_random_seed(seed)
    sx, sy = MinMaxScaler().fit(X), MinMaxScaler().fit(y.reshape(-1, 1))
    m = Sequential([Input((X.shape[1],))] + [Dense(u, activation=a) for u, a in zip(UNITS, spec["acts"])] + [Dense(1)])
    m.compile(optimizer="adam", loss="mean_squared_error")
    m.fit(sx.transform(X), sy.transform(y.reshape(-1, 1)), epochs=spec["epochs"], batch_size=spec["batch"], verbose=0)
    return lambda Z: sy.inverse_transform(m.predict(sx.transform(Z), verbose=0)).ravel()


def metr(y, p):
    return {"MAE": mean_absolute_error(y, p), "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "MAPE_%": float(np.mean(np.abs(p - y) / y) * 100), "R2": r2_score(y, p)}


results = {"growth_2012_2022": growth, "models": {}}
fut_rows, ho_rows, fit_rows = [], [], []

for name, spec in MODELS.items():
    X, y = df[spec["X"]].values, df[spec["y"]].values
    tr = df.index.values <= TRAIN_END
    years = df.index.values
    res = {}

    # --- LR
    lr_ho = fit_lr(X[tr], y[tr])
    p_ho = lr_ho.predict(X[~tr])
    lr = fit_lr(X, y)
    res["LR"] = {"train_1975_2012": metr(y[tr], lr_ho.predict(X[tr])), "test_2013_2022": metr(y[~tr], p_ho),
                 "full_fit": metr(y, lr.predict(X)),
                 "coef_full": dict(zip(spec["X"], map(float, lr.coef_))), "intercept_full": float(lr.intercept_)}
    preds = {"LR": (lr.predict(scen[spec["X"]].values), lr.predict(scen_known[spec["X"]].values))}
    ho = {"LR": p_ho}
    fit = {"LR": lr.predict(X)}

    # --- ANN, N_SEEDS seeds
    P_ho, P_tr, P_fut, P_known, P_fit = [], [], [], [], []
    for s in range(N_SEEDS):
        f_ho = fit_ann(X[tr], y[tr], spec, 42 + s)
        P_ho.append(f_ho(X[~tr])); P_tr.append(f_ho(X[tr]))
        f = fit_ann(X, y, spec, 42 + s)
        P_fut.append(f(scen[spec["X"]].values)); P_known.append(f(scen_known[spec["X"]].values)); P_fit.append(f(X))
    P_ho, P_fut, P_known = map(np.array, (P_ho, P_fut, P_known))
    seed_mape = [float(np.mean(np.abs(p - y[~tr]) / y[~tr]) * 100) for p in P_ho]
    res["ANN"] = {"train_1975_2012": metr(y[tr], np.mean(P_tr, 0)), "test_2013_2022": metr(y[~tr], P_ho.mean(0)),
                  "full_fit": metr(y, np.mean(P_fit, 0)),
                  "test_MAPE_seed_mean": float(np.mean(seed_mape)), "test_MAPE_seed_sd": float(np.std(seed_mape, ddof=1)),
                  "fut2035_seed_sd_MWh": float(P_fut[:, -1].std(ddof=1))}
    preds["ANN"] = (P_fut.mean(0), P_known.mean(0))
    ho["ANN"] = P_ho.mean(0)
    fit["ANN"] = np.mean(P_fit, 0)
    for k in ("LR", "ANN"):
        for i, yr in enumerate(FUT):
            fut_rows.append(dict(model=name, method=k, year=int(yr), pred_MWh=preds[k][0][i],
                                 pred_known_inputs_MWh=preds[k][1][i],
                                 sd_MWh=(P_fut[:, i].std(ddof=1) if k == "ANN" else 0.0)))
        for i, yr in enumerate(years[~tr]):
            ho_rows.append(dict(model=name, method=k, year=int(yr), actual_MWh=y[~tr][i], pred_MWh=ho[k][i]))
        for i, yr in enumerate(years):
            fit_rows.append(dict(model=name, method=k, year=int(yr), actual_MWh=y[i], fit_MWh=fit[k][i]))
    results["models"][name] = res
    print(name, json.dumps({k: {kk: {m: round(v, 4) for m, v in vv.items()} if isinstance(vv, dict) and kk != "coef_full" else vv
                                for kk, vv in r.items() if kk not in ("coef_full",)} for k, r in res.items()}, default=str))

fut = pd.DataFrame(fut_rows)
target = {"M1": "EP", "M2": "EC", "M3": "EC"}
fut["actual_MWh"] = [ACTUAL.loc[y, target[m]] if y in ACTUAL.index else np.nan for m, y in zip(fut.model, fut.year)]
fut["err_pct"] = (fut.pred_MWh - fut.actual_MWh) / fut.actual_MWh * 100
fut["err_known_pct"] = (fut.pred_known_inputs_MWh - fut.actual_MWh) / fut.actual_MWh * 100
fut.to_csv(outdir / "forecast_2023_2035.csv", index=False)
pd.DataFrame(ho_rows).to_csv(outdir / "holdout_2013_2022.csv", index=False)
pd.DataFrame(fit_rows).to_csv(outdir / "insample_fit_1975_2022.csv", index=False)
pd.Series(TUEP_PLAN_PATH, name="TUEP_plan_TWh").to_csv(outdir / "tuep_plan_path.csv")
with open(outdir / "results.json", "w") as f:
    json.dump(results, f, indent=1, default=float)
print(fut[fut.year <= 2025].round(2).to_string())
