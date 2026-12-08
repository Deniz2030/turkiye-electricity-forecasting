# Türkiye electricity production and consumption forecasting: data, code and trained models (1975–2035)

Data, code and trained models of the article

> Seymur Guliyev, Coskun Deniz. *Forecasting Türkiye’s electricity production and consumption to 2035 against the national energy plan*. Manuscript under review, 2026.

**If you use the dataset, the code or the trained models, please cite the article above** (see also `CITATION.cff`;
the full reference will be added here on publication).

Code: MIT licence (`LICENSE`). Data, results, trained models and figures: CC BY 4.0 (`LICENSE-DATA`).

## Contents
- `data/` annual dataset 1975-2022 (`electricity_dataset.csv`), per-cell source codes (`provenance.csv`), official 2023-2025 values
- `source_extracts/` the published values the dataset is built from
- `verification/` independent tabulations used to check the TEIAS series
- `code/` all scripts; `run_all.sh` reproduces every result
- `results/` model outputs; `results/tables.json` holds every number quoted in the article
- `figures/` figures of the article

## Sources of the data
| Variable(s) | Years | Source |
|---|---|---|
| Installed capacity, gross production, generation by source | 1975-2022 | TEIAS electricity statistics (www.teias.gov.tr); 1975-1980 as tabulated from TEIAS data in Sekerci Oztura H, Polat S, EMO Bilimsel Dergi 2020 (YEKSEM 2019 special issue) 49-58, Tables 1 and 3 |
| Net consumption, total and five consumer groups | 1980-2022 | TEDAS, 2023 Yili Turkiye Elektrik Dagitim Sektor Raporu (May 2024), Table 6, p. 15 - values as published |
| Net consumption | 1975 | TEIAS, as listed in Sekerci Oztura & Polat (2020), Table 1 (13,491.7 GWh) |
| Net consumption | 1976-1979 | ESTIMATE: TEIAS gross demand (same article, Table 3) x net/gross-demand ratio interpolated linearly between 1975 (0.858) and 1980 (0.829) |
| Consumer groups | 1975-1979 | ESTIMATE: totals split with the 1980 TEDAS shares |
| Population (SP.POP.TOTL), GDP constant 2015 US$ (NY.GDP.MKTP.KD), merchandise imports/exports current US$ (TM.VAL.MRCH.CD.WT, TX.VAL.MRCH.CD.WT) | 1975-2022 | World Bank, World Development Indicators (last updated 11 Nov 2026); GDP and trade in million US$ |
| Official 2023-2025 values (ex-post check) | 2023-2025 | TEDAS 2024 and 2025 sector reports; MENR announcements (see the article) |

Every cell of `data/electricity_dataset.csv` has a source code in `data/provenance.csv`
(TEIAS, TEDAS_Table6, ESTIMATE_gross_demand_x_interpolated_ratio, ESTIMATE_1980_TEDAS_share, WorldBank_WDI, DERIVED).
In total 4 of 48 net-consumption values and 25 of 240 consumer-group values are estimates.
`data/electricity_dataset.csv` is rebuilt exactly by `code/build_dataset.py` from the files in `source_extracts/`. The column names of `source_extracts/tedas2023_table6.csv` are English renderings of the column codes used when transcribing the TEDAŞ table (YIL = year, MESKEN = residential, KOY = village, TICARET_KAMU = commerce_public, SANAYI = industry, TARIMSAL = agriculture, AYDINLATMA = lighting, TOPLAM = total).

Cross-checks (`verification/`): installed capacity against TEIAS capacity tables; gross production and generation
by source against the TEIAS balance in Sekerci Oztura & Polat (2020), the Our World in Data energy dataset
(github.com/owid/energy-data, 1985-2017) and the official 2022 breakdown (7th State of the Environment Report of
Turkiye, Table 16); World Bank series against the World Bank database. No discrepancy beyond rounding or documented
differences of definition was found.

## Notes
- LR inputs are standardised before estimation (`lr_scaled.py`); coefficients are reported in original units.
- ANN results are means over 10 seeds (5 in the rolling-origin and sensitivity runs); minor differences can occur across
  TensorFlow versions and hardware.
- The 2023-2035 input scenario (`results/models/scenario_2023_2035.csv`) is built in `forecast_pipeline.py` from the
  Turkiye National Energy Plan (MENR 2022) and 2012-2022 growth rates, as described in Section 4.5 of the article.

## What-if forecasts with the trained models
The trained models are in `models/` (LR and ten ANN seeds per model; trained on 1975-2022). The plan-based input path
2023-2035 is `whatif/plan_inputs.csv` (generation by source in TWh). To see the forecasts under other assumptions,
write a small CSV with the values you want to change, e.g. `my_case.csv`:

    year,variable,value
    2029,Installed Power (MW),140000
    2029,Coal (TWh),110

and run

    python3 code/what_if.py models whatif/plan_inputs.csv my_case.csv my_result.csv

The script prints the forecasts of every model for 2023-2035 within seconds; without a change file (`-`) it
reproduces the forecasts of the article. `whatif/example_*.csv` are the three examples of Section 5.6.

`code/ann_diagram.py` draws the network structure diagram (`figures/fig_ann.pdf`, vector, and `figures/fig_ann.png`).
