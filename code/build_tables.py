"""Collects every number used in the manuscript tables into tables.json.
Usage: python build_tables.py <pipeline_out> <arima_out> <out.json>"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd

p1, ar, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
R = json.load(open(p1 / "results.json"))
fut = pd.read_csv(p1 / "forecast_2023_2035.csv")
af = pd.read_csv(ar / "arima_future_2023_2035.csv")
ah = pd.read_csv(ar / "arima_holdout_2013_2022.csv")
AS = json.load(open(ar / "arima_summary.json"))
tuep = pd.read_csv(p1 / "tuep_plan_path.csv", index_col=0).iloc[:, 0]
scen = pd.read_csv(p1 / "scenario_2023_2035.csv", index_col=0)
T = {}

# Table: hold-out metrics (2013-2022) + training MAPE
rows = []
for m, tgt in [("M1", "GrossProduction"), ("M2", "NetConsumption"), ("M3", "NetConsumption")]:
    for meth in ("LR", "ANN"):
        r = R["models"][m][meth]
        te, tr = r["test_2013_2022"], r["train_1975_2012"]
        rows.append([m, meth, tr["MAPE_%"], te["MAE"] / 1e6, te["RMSE"] / 1e6, te["MAPE_%"], te["R2"]])
    a = ah[ah.target == tgt]
    e = a.arima_MWh - a.actual_MWh
    ss = ((a.actual_MWh - a.actual_MWh.mean()) ** 2).sum()
    rows.append([m, "ARIMA", None, e.abs().mean() / 1e6, np.sqrt((e ** 2).mean()) / 1e6, a["APE_%"].mean(),
                 1 - (e ** 2).sum() / ss])
T["holdout"] = rows
T["ann_seed"] = {m: [R["models"][m]["ANN"]["test_MAPE_seed_mean"], R["models"][m]["ANN"]["test_MAPE_seed_sd"]] for m in R["models"]}
T["fullfit_R2"] = {m: {k: R["models"][m][k]["full_fit"]["R2"] for k in ("LR", "ANN")} for m in R["models"]}
T["lr_coef"] = {m: R["models"][m]["LR"]["coef_full"] for m in R["models"]}
T["lr_int"] = {m: R["models"][m]["LR"]["intercept_full"] for m in R["models"]}

# Table: forecasts 2023-2035 (TWh)
f = fut.pivot_table(index="year", columns=["model", "method"], values="pred_MWh") / 1e6
fc = []
for y in range(2023, 2036):
    fc.append([y, f.loc[y, ("M1", "LR")], f.loc[y, ("M1", "ANN")],
               af[(af.target == "GrossProduction") & (af.year == y)].arima_MWh.item() / 1e6, tuep.loc[y],
               f.loc[y, ("M2", "LR")], f.loc[y, ("M2", "ANN")], f.loc[y, ("M3", "LR")], f.loc[y, ("M3", "ANN")],
               af[(af.target == "NetConsumption") & (af.year == y)].arima_MWh.item() / 1e6])
T["forecast"] = fc
T["arima_pi"] = {t: {int(r.year): [r.lo95_MWh / 1e6, r.hi95_MWh / 1e6] for r in af[af.target == t].itertuples()} for t in af.target.unique()}
T["ann_sd2035"] = {m: R["models"][m]["ANN"]["fut2035_seed_sd_MWh"] / 1e6 for m in R["models"]}

# Table: ex-post
act = {"EP": {2023: 331.1489, 2024: 354.5702, 2025: 362.992}, "EC": {2023: 289.3717, 2024: 308.6739}}
ex = []
def add(label, tgt, vals, known=None):
    errs = []
    row = [label, tgt]
    for y in (2023, 2024, 2025):
        a = act[tgt].get(y)
        v = vals.get(y)
        e = (v - a) / a * 100 if (a is not None and v is not None) else None
        if e is not None: errs.append(abs(e))
        row += [v, e]
    row.append(float(np.mean(errs)))
    if known is not None:
        ek = [abs((known[y] - act[tgt][y]) / act[tgt][y] * 100) for y in act[tgt]]
        row.append(float(np.mean(ek)))
    else:
        row.append(None)
    ex.append(row)
for m, tgt in [("M1", "EP"), ("M2", "EC"), ("M3", "EC")]:
    for meth in ("LR", "ANN"):
        s = fut[(fut.model == m) & (fut.method == meth)].set_index("year")
        add(f"{m}-{meth}", tgt, (s.pred_MWh / 1e6).to_dict(), (s.pred_known_inputs_MWh / 1e6).to_dict())
for t, tgt in [("GrossProduction", "EP"), ("NetConsumption", "EC")]:
    s = af[af.target == t].set_index("year")
    add("ARIMA", tgt, (s.arima_MWh / 1e6).to_dict())
add("TUEP", "EP", tuep.to_dict())
T["expost"] = ex

# scenario table
T["scenario"] = [[int(y), scen.loc[y, "Installed Power (MW)"] / 1e3, scen.loc[y, "Gross Production (MWh)"] / 1e6,
                  scen.loc[y, "EGCoalRatio"] * 100, scen.loc[y, "EGNaturalGasRatio"] * 100,
                  scen.loc[y, "EGHydroelectricEnergyRatio"] * 100, scen.loc[y, "EGRenewableRatio"] * 100,
                  scen.loc[y, "Population"] / 1e6] for y in (2023, 2025, 2030, 2035)]
T["growth"] = {k: (v * 100 if isinstance(v, (int, float)) else v) for k, v in R["growth_2012_2022"].items()}
T["arima"] = {k: {"order": v["selected_order_full"], "aicc": v["chosen_AICc"], "top5": v["top5_AICc"],
                  "unit_root": v["unit_root"], "lb": v["ljung_box_p"], "params": v["params"],
                  "ins": v["insample_metrics"], "ho_order": v["holdout_order"], "ho": v["holdout_2013_2022"]} for k, v in AS.items()}
json.dump(T, open(out, "w"), indent=1, default=float)
print(json.dumps({k: T[k] for k in ("holdout", "expost", "scenario", "ann_seed", "fullfit_R2", "ann_sd2035")}, indent=0, default=lambda x: round(x, 3))[:6000])

# ---- extensions (naive drift, rolling origin, sensitivity), if available
ext = Path(sys.argv[4]) if len(sys.argv) > 4 else None
if ext and ext.exists():
    nd = json.load(open(ext / "naive_drift.json"))
    T["naive"] = nd
    for tgt in ("EP", "EC"):
        add("Naive", tgt, {int(k): v for k, v in nd[tgt].items()})
    T["expost"] = ex
    ro = pd.read_csv(ext / "rolling_origin.csv")
    g = ro.groupby(["target", "model", "method"]).ape
    T["rolling"] = [[t, m, me, float(a), float(md), float(sd), float(x9)] for (t, m, me), a, md, sd, x9 in zip(
        g.mean().index, g.mean().values, g.median().values, g.std().values,
        ro[ro.origin != 2009].groupby(["target", "model", "method"]).ape.mean().values)]
    byh = ro.pivot_table(index=["target", "model", "method"], columns="h", values="ape", aggfunc="mean")
    T["rolling_h"] = [[t, m, me] + [float(v) for v in row] for (t, m, me), row in zip(byh.index, byh.values)]
    se = pd.read_csv(ext / "scenario_sensitivity.csv")
    pv = se[se.year.isin([2030, 2035])].pivot_table(index=["model", "method", "year"], columns="scenario", values="TWh")
    T["sens"] = [[m, me, int(y), float(r["low"]), float(r["base"]), float(r["high"])] for (m, me, y), r in pv.iterrows()]
    json.dump(T, open(out, "w"), indent=1, default=float)
    print("extensions added")
