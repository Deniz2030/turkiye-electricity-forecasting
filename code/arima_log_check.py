"""Hold-out check of a log-level ARIMA specification (reported in Section 3.3 of the article).
Usage: python arima_log_check.py <data.csv> <out.json>"""
import sys, json, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import itertools
from statsmodels.tsa.arima.model import ARIMA
def aicc(r):
    k = len(r.params); return r.aic + 2 * k * (k + 1) / max(r.nobs - k - 1, 1)
def fit_order(y, o): return ARIMA(y, order=o, trend="t" if o[1] == 1 else "n").fit()
def select_order(y):  # same rule as arima_forecast.py
    rows = []
    for p, d, q in itertools.product(range(4), (1, 2), range(4)):
        try: rows.append(((p, d, q), aicc(fit_order(y, (p, d, q)))))
        except Exception: pass
    amin = min(r[1] for r in rows); near = sorted([r for r in rows if r[1] - amin <= 2], key=lambda r: (r[0][0] + r[0][2], r[1]))
    return [near[0]]
df = pd.read_csv(sys.argv[1]).set_index("Years")
out = {}
for k, c in [("GrossProduction", "Gross Production (MWh)"), ("NetConsumption", "Net Consumption (MWh)")]:
    y = df[c]; tr = np.log(y.loc[:2012].values); te = y.loc[2013:2022].values
    o = select_order(tr)[0][0]; f = np.exp(fit_order(tr, o).forecast(10))
    out[k] = {"order": o, "MAPE": float(np.mean(np.abs(f - te) / te) * 100)}
json.dump(out, open(sys.argv[2], "w"), indent=1); print(out)
