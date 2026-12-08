#!/bin/bash
# Reproduces all results of the article (about 40 min on 2 CPU cores). Python 3.11+, numpy, pandas, scikit-learn,
# statsmodels, tensorflow/keras, matplotlib.
set -e; cd "$(dirname "$0")"
python3 code/build_dataset.py source_extracts/teias_production_side_1975_2022.csv source_extracts/tedas2023_table6.csv source_extracts/worldbank_wdi_TUR.csv data
python3 - <<'X'
import pandas as pd; d = pd.read_csv('data/electricity_dataset.csv'); d[d.Years >= 1980].to_csv('data/electricity_dataset_from1980.csv', index=False)
X
python3 code/arima_forecast.py data/electricity_dataset.csv data/actuals_official_2023_2025.csv results/arima
python3 code/forecast_pipeline.py data/electricity_dataset.csv results/models 10
python3 code/evaluation_extensions.py data/electricity_dataset.csv results/models results/ext 5
python3 code/arima_log_check.py data/electricity_dataset.csv results/arima_log_check.json
python3 code/arima_forecast.py data/electricity_dataset_from1980.csv data/actuals_official_2023_2025.csv results/arima_1980
python3 code/forecast_pipeline.py data/electricity_dataset_from1980.csv results/models_1980 10
python3 code/build_tables.py results/models results/arima results/tables.json results/ext
python3 code/make_figures.py results/models results/arima figures
python3 code/make_fig_rolling.py results/ext figures
python3 code/make_heatmap.py data/electricity_dataset.csv figures results/heat.json
python3 code/flowchart.py figures
python3 code/build_tables.py results/models_1980 results/arima_1980 results/tables_1980.json
python3 - <<'X'
import json   # add the heatmap, log-ARIMA check and 1980-start results to the table file
T = json.load(open('results/tables.json')); B = json.load(open('results/tables_1980.json'))
T['heat'] = json.load(open('results/heat.json')); T['arima_log'] = json.load(open('results/arima_log_check.json'))
T['s1980'] = {'holdout': B['holdout'], 'expost': B['expost'], 'f35': [r for r in B['forecast'] if r[0] == 2035][0],
              'order_EC': B['arima']['NetConsumption']['order'], 'order_EP': B['arima']['GrossProduction']['order']}
json.dump(T, open('results/tables.json', 'w'), indent=1)
X
python3 code/train_save_models.py data/electricity_dataset.csv models M1,M2,M3
python3 code/make_plan_inputs.py data/electricity_dataset.csv whatif/plan_inputs.csv
python3 code/make_examples.py whatif/plan_inputs.csv whatif
python3 code/what_if.py models whatif/plan_inputs.csv - results/whatif/out_plan.csv
for e in coal_plateau akkuyu_current akkuyu_late gdp_ovp; do
  python3 code/what_if.py models whatif/plan_inputs.csv whatif/example_$e.csv results/whatif/out_$e.csv; done
cp whatif/example_*.csv results/whatif/ && python3 code/summarise_examples.py results/whatif whatif/plan_inputs.csv results/whatif/examples.json
# network structure diagram (Fig. 1 of the article)
python3 code/ann_diagram.py figures
