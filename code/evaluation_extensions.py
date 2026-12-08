"""
Robustness extensions
 A. naive benchmark: random walk with drift (drift = mean annual change over the estimation sample)
 B. rolling-origin evaluation: origins 2008-2015, model estimated on 1975-origin,
    forecasts for origin+1 ... origin+7 (horizons 1-7); LR / ANN (observed inputs), ARIMA(0,2,1)
    re-estimated at each origin, naive drift
 C. scenario sensitivity: low / high variants in which the projected change of every
    non-share input relative to 2022 is scaled by 0.75 / 1.25 (shares unchanged)

Usage: python evaluation_extensions.py <data.csv> <model_out> <outdir> [n_seeds]
"""
import os, sys, json, warnings
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))
from lr_scaled import ScaledLR as LinearRegression
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.arima.model import ARIMA

data_csv, p1, outdir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
N_SEEDS = int(sys.argv[4]) if len(sys.argv) > 4 else 5
outdir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(data_csv).rename(columns={"EU- Natural Gas (MWh)": "EG- Natural Gas (MWh)"}).astype(float)
df["Years"] = df["Years"].astype(int); df = df.set_index("Years")
EP, EC = "Gross Production (MWh)", "Net Consumption (MWh)"
src = {"EGNaturalGasRatio": "EG- Natural Gas (MWh)", "EGHydroelectricEnergyRatio": "EG- Hydroelectric Energy (MWh)",
       "EGCoalRatio": "EG- Coal and Derivatives (MWh)", "EGPetrolRatio": "EG- Liquid Fuel (MWh)",
       "EGRenewableRatio": "EG- Renewable Energy and Waste (MWh)"}
for r, c in src.items():
    df[r] = df[c] / df[EP]
RATIOS = list(src)
SECT = [c for c in df.columns if c.startswith("EC- ")]
MODELS = {
    "M1": dict(X=["Installed Power (MW)", "Population"] + RATIOS + ["GDP", "Import", "Export"], y=EP,
               acts=["relu", "linear", "linear", "relu", "linear"], epochs=255, batch=16),
    "M2": dict(X=[EP, "Population"] + RATIOS + ["GDP", "Import", "Export"], y=EC, acts=["linear"] * 5, epochs=100, batch=32),
    "M3": dict(X=["GDP", "Population"] + SECT, y=EC, acts=["relu"] * 5, epochs=180, batch=8),
}
UNITS = [256, 128, 64, 32, 16]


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


def naive_drift(y, h):
    return y[-1] + np.arange(1, h + 1) * (y[-1] - y[0]) / (len(y) - 1)


def _aicc(r):
    k = len(r.params); return r.aic + 2 * k * (k + 1) / max(r.nobs - k - 1, 1)


def arima_auto(y, h):
    """same rule as arima_forecast.py: p,q in 0..3, d in {1,2}, AICc, parsimony within 2 units"""
    import itertools
    rows = []
    for p, d, q in itertools.product(range(4), (1, 2), range(4)):
        try:
            r = ARIMA(y, order=(p, d, q), trend="t" if d == 1 else "n").fit()
            rows.append(((p, d, q), _aicc(r), r))
        except Exception:
            pass
    amin = min(r[1] for r in rows)
    near = sorted([r for r in rows if r[1] - amin <= 2.0], key=lambda r: (r[0][0] + r[0][2], r[1]))
    return near[0][2].forecast(h), near[0][0]


ORDERS = {}


def arima021(y, h):
    fc, order = arima_auto(y, h)
    ORDERS.setdefault("last", []).append(order)
    return fc


# ---------------- B. rolling origin
H = 7
ORIGINS = range(2008, 2016)
rows = []
for o in ORIGINS:
    tr = df.index <= o
    te_years = [o + k for k in range(1, H + 1)]
    te = df.index.isin(te_years)
    for tgt_name, col in (("EP", EP), ("EC", EC)):
        y = df.loc[tr, col].values
        for meth, fc in (("Naive drift", naive_drift(y, H)), ("ARIMA", arima021(y, H))):
            for k, yr in enumerate(te_years):
                rows.append(dict(origin=o, h=k + 1, year=yr, target=tgt_name, model="–", method=meth,
                                 pred=fc[k], actual=df.loc[yr, col]))
    for name, spec in MODELS.items():
        X, y = df[spec["X"]].values, df[spec["y"]].values
        tgt_name = "EP" if spec["y"] == EP else "EC"
        lr = LinearRegression().fit(X[tr], y[tr])
        p_lr = lr.predict(X[te])
        P = np.mean([fit_ann(X[tr], y[tr], spec, 42 + s)(X[te]) for s in range(N_SEEDS)], axis=0)
        for k, yr in enumerate(te_years):
            rows.append(dict(origin=o, h=k + 1, year=yr, target=tgt_name, model=name, method="LR", pred=p_lr[k], actual=y[te][k]))
            rows.append(dict(origin=o, h=k + 1, year=yr, target=tgt_name, model=name, method="ANN", pred=P[k], actual=y[te][k]))
    print("origin", o, "done", flush=True)
ro = pd.DataFrame(rows)
ro["ape"] = (ro.pred - ro.actual).abs() / ro.actual * 100
ro.to_csv(outdir / "rolling_origin.csv", index=False)
json.dump([str(o) for o in ORDERS.get("last", [])], open(outdir / "rolling_arima_orders.json", "w"))
summ = ro.groupby(["target", "model", "method"]).ape.agg(["mean", "std"]).reset_index()
byh = ro.pivot_table(index=["target", "model", "method"], columns="h", values="ape", aggfunc="mean").reset_index()
summ.to_csv(outdir / "rolling_origin_summary.csv", index=False)
byh.to_csv(outdir / "rolling_origin_by_h.csv", index=False)
print(summ.round(2).to_string()); print(byh.round(2).to_string())

# ---------------- A. naive drift for 2023-2035 + hold-out 2013-2022
fut_years = np.arange(2023, 2036)
nd = {}
for tgt_name, col in (("EP", EP), ("EC", EC)):
    y = df[col].values
    nd[tgt_name] = dict(zip(map(int, fut_years), naive_drift(y, len(fut_years)) / 1e6))
    yt = df.loc[df.index <= 2012, col].values
    fc = naive_drift(yt, 10)
    act = df.loc[2013:2022, col].values
    nd[tgt_name + "_holdout"] = {"MAE": float(np.mean(np.abs(fc - act)) / 1e6),
                                 "RMSE": float(np.sqrt(np.mean((fc - act) ** 2)) / 1e6),
                                 "MAPE": float(np.mean(np.abs(fc - act) / act) * 100),
                                 "R2": float(1 - np.sum((act - fc) ** 2) / np.sum((act - act.mean()) ** 2))}
json.dump(nd, open(outdir / "naive_drift.json", "w"), indent=1)
print(json.dumps({k: v for k, v in nd.items() if "holdout" in k}, indent=1))
print({k: {y: round(v, 1) for y, v in nd[k].items() if y in (2023, 2024, 2025, 2030, 2035)} for k in ("EP", "EC")})

# ---------------- C. scenario sensitivity
base = pd.read_csv(p1 / "scenario_2023_2035.csv", index_col=0)
NONSHARE = [c for c in base.columns if c not in RATIOS]
sens = []
for label, f in (("low", 0.75), ("base", 1.0), ("high", 1.25)):
    sc = base.copy()
    for c in NONSHARE:
        sc[c] = df.loc[2022, c] + f * (base[c] - df.loc[2022, c])
    for name, spec in MODELS.items():
        X, y = df[spec["X"]].values, df[spec["y"]].values
        lr = LinearRegression().fit(X, y).predict(sc[spec["X"]].values)
        ann = np.mean([fit_ann(X, y, spec, 42 + s)(sc[spec["X"]].values) for s in range(N_SEEDS)], axis=0)
        for meth, p in (("LR", lr), ("ANN", ann)):
            for yr, v in zip(sc.index, p):
                sens.append(dict(scenario=label, model=name, method=meth, year=int(yr), TWh=v / 1e6))
    print("scenario", label, "done", flush=True)
sens = pd.DataFrame(sens)
sens.to_csv(outdir / "scenario_sensitivity.csv", index=False)
print(sens[sens.year.isin([2030, 2035])].pivot_table(index=["model", "method", "year"], columns="scenario", values="TWh").round(1).to_string())
