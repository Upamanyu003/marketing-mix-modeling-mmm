# Marketing Mix Modelling

A reproducible case study of daily sales forecasting, media response, and fixed-budget scenario analysis. The workbook covers 2,613 daily observations for one TV manufacturer from January 2010 to February 2017. The original data source, expense units, and collection method have not been independently verified.

## Run the project

Use Python 3.12 from the repository directory. Install the analysis dependencies and open [MMM.ipynb](MMM.ipynb) in JupyterLab. Run all cells in order.

```sh
python -m pip install -r requirements.txt jupyterlab
python -m jupyterlab MMM.ipynb
```

Run the regression tests with `python -m unittest -v`. The tests check that the model uses training-only media scales, adstock respects time order, scenario estimates match direct predictions, and the solver preserves the fixed budget.

## Historical backtest

The first 80% of observations are used for development. Four expanding folds select the Ridge penalty and, for the media models, the shared adstock decay and Hill parameters. Each fit uses only its training period to estimate media scales and standardize features. Gaps and duplicate dates are rejected. The final 523 days, from 22 September 2015 to 25 February 2017, serve as a retrospective holdout. This period was already examined during the project audit.

| Task | Model | Holdout RMSE | Holdout R² |
| --- | --- | ---: | ---: |
| One-day forecast | Repeat yesterday's sales | $235,959 | 0.882 |
| One-day forecast | Repeat sales from one week earlier | $450,495 | 0.568 |
| One-day forecast | Ridge with controls and lagged sales | $494,818 | 0.479 |
| One-day forecast | Ridge with controls, lagged sales and media | $495,607 | 0.477 |
| Conditional planning | Repeat the last observed week from the cutoff | $1,525,458 | −3.952 |
| Conditional planning | Ridge with calendar and business controls | $2,188,619 | −9.193 |
| Conditional planning | Ridge with controls and media | $2,187,581 | −9.183 |

The one-day models use actual sales through the previous day. Ridge also relies on the current day's observed inputs. Planning models receive observed spend, price and economic controls for the historical period, with no sales from inside that period. The planning MMM underperformed the controls-only model in forward development validation. It also trailed the fixed-origin baseline on the holdout. Development validation selected zero adstock decay for this workbook.

## Media returns and budget scenarios

- **Channel identification.** TV and Newspaper spend have a development-period correlation of 0.988. The model pools them and the scenario scales both together while preserving their historical daily mix. The model does not estimate separate TV and Newspaper returns.
- **Channel returns.** The notebook compares predicted revenue at observed spend with predicted revenue when a channel's in-period spend is set to zero, keeping earlier carryover and other features fixed. The reported ratio is model-implied sales revenue per unit of spend (ROAS), assuming comparable currency units. Zero spend is an extrapolation. The notebook also reports the revenue change per additional spend unit under a +1% scenario. Assessing profit requires margin data.
- **Fixed-budget scenario.** The solver compares allocations within ±20% of each channel's historical spend and recalculates the adstock and saturation responses. It preserves the total budget and each channel's relative timing. It reports an exploratory scenario rather than a live budget recommendation.
- **Evidence limits.** Estimated local returns for the TV/Newspaper bundle, Radio and SMS change sign across development windows. This one observational series provides no independent calibration for causal incrementality. Budget decisions would require a stronger backtest and independent evidence, such as a spend experiment.

The conditional scenarios use the definitions of historical and marginal returns outlined in [Google Meridian's guide to media response curves](https://developers.google.com/meridian/docs/post-modeling/roi-mroi-response-curves).
