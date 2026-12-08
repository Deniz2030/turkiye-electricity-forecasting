"""Summarise the what-if examples for the article: model forecasts relative to the plan path, and a simple energy
accounting of the generation that replaces the missing coal reduction or nuclear output.

Accounting assumptions (stated in the article): net efficiency 55% for combined-cycle gas and 38% for coal plants;
IPCC 2006 default CO2 emission factors for stationary combustion in energy industries: natural gas 56.1 t/TJ,
other bituminous coal 94.6 t/TJ, lignite 101.0 t/TJ.

Usage: python summarise_examples.py <whatif_dir> <plan_inputs.csv> <out.json>
"""
import sys, json
from pathlib import Path
import pandas as pd

d, P = Path(sys.argv[1]), pd.read_csv(sys.argv[2], index_col="year")
pl = pd.read_csv(d / "out_plan.csv", index_col=0)
EFF = {"gas": 0.55, "coal": 0.38}
EF = {"gas": 56.1, "coal_lo": 94.6, "coal_hi": 101.0}          # t CO2 per TJ of fuel
mt_per_twh = lambda fuel, ef: 3.6e3 / EFF[fuel] * ef / 1e6      # Mt CO2 per TWh of electricity (3.6e3 TJ per TWh)
out = {"assumptions": {"eff": EFF, "ef_t_per_TJ": EF}, "examples": {}}
for e in ["coal_plateau", "akkuyu_current", "akkuyu_late", "gdp_ovp"]:
    o = pd.read_csv(d / f"out_{e}.csv", index_col=0)
    ch = pd.read_csv(d / f"example_{e}.csv")
    rec = {"forecast": {int(y): {c: float(o.loc[y, c]) for c in o.columns} for y in o.index},
           "delta": {int(y): {c: float(o.loc[y, c] - pl.loc[y, c]) for c in o.columns if "sd" not in c} for y in o.index}}
    if e == "coal_plateau":
        x = ch[ch.variable == "Coal (TWh)"].set_index("year").value - P["Coal (TWh)"]
        x = x.dropna()
        rec["extra_TWh"] = {int(k): float(v) for k, v in x.items()}
        rec["extra_cum_TWh"] = float(x.sum())
        rec["co2_Mt_2035"] = [x[2035] * mt_per_twh("coal", EF["coal_lo"]), x[2035] * mt_per_twh("coal", EF["coal_hi"])]
        rec["co2_Mt_cum"] = [x.sum() * mt_per_twh("coal", EF["coal_lo"]), x.sum() * mt_per_twh("coal", EF["coal_hi"])]
    if e.startswith("akkuyu"):
        g = ch[ch.variable == "Natural gas (TWh)"].set_index("year").value - P["Natural gas (TWh)"]
        g = g.dropna()
        rec["gas_extra_TWh"] = {int(k): float(v) for k, v in g.items()}
        rec["gas_fuel_TWh"] = {int(k): float(v / EFF["gas"]) for k, v in g.items()}
    if e == "gdp_ovp":
        gd = ch.set_index("year").value
        rec["gdp_2035_change_pct"] = float(100 * (gd[2035] / P.loc[2035, "GDP"] - 1))
    out["examples"][e] = rec
cur, late = out["examples"]["akkuyu_current"]["gas_extra_TWh"], out["examples"]["akkuyu_late"]["gas_extra_TWh"]
diff = {y: late.get(y, 0) - cur.get(y, 0) for y in sorted(set(cur) | set(late))}
diff = {y: v for y, v in diff.items() if abs(v) > 1e-9}
out["akkuyu_one_year"] = {"gas_extra_TWh": diff, "cum_TWh": sum(diff.values()),
                          "co2_Mt_cum": sum(diff.values()) * mt_per_twh("gas", EF["gas"]),
                          "gas_fuel_TWh_per_year": max(diff.values()) / EFF["gas"],
                          "co2_Mt_per_year": max(diff.values()) * mt_per_twh("gas", EF["gas"])}
out["akkuyu_current_gap_2025_2029_TWh"] = sum(v for y, v in cur.items() if 2025 <= y <= 2029)
out["plan"] = {int(y): {c: float(pl.loc[y, c]) for c in pl.columns} for y in pl.index}
json.dump(out, open(sys.argv[3], "w"), indent=1)
print(json.dumps({k: out[k] for k in ("akkuyu_one_year", "akkuyu_current_gap_2025_2029_TWh")}, indent=1))
c = out["examples"]["coal_plateau"]; print("coal", c["extra_TWh"], c["extra_cum_TWh"], c["co2_Mt_2035"], c["co2_Mt_cum"])
