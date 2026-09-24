# ML Model Evaluation

Evaluation method: chronological 80/20 holdout, per destination zone.
The final 20% of rows are held out as test data; no future rows are used for training.

| Destination Zone | Train Rows | Test Rows | MAE (visitors) | RMSE (visitors) | MAPE | R² |
|---|---:|---:|---:|---:|---:|---:|
| Chandaka Nature Sanctuary | 24 | 6 | 77.17 | 93.20 | 39.90% | -0.8155 |
| Chilika Eco-Lagoon Reserve | 24 | 6 | 232.93 | 272.44 | 26.89% | -0.6199 |
| Old Town Heritage Zone | 24 | 6 | 349.98 | 403.25 | 20.94% | -0.0093 |

Interpretation:
- This is a regression/forecasting model, so a single classification "accuracy" percentage is not appropriate.
- Lower MAE/RMSE/MAPE is better.
- R² near 1 is better; negative R² means the model performs worse than a simple test-set mean baseline.
- These results show the current LinearRegression prototype is not highly accurate, especially for the small historical dataset. Do not claim a high accuracy percentage.
- More destination-specific and longer historical data, plus features such as season, holidays, weather, and events, should improve the model.

Crowd map note:
The `/api/crowd-live` endpoint is a dynamic estimate, not an exact live headcount. Nandankanan now uses a lower destination-specific baseline and overnight suppression so it does not incorrectly show "High" simply because the broader Bhubaneswar zone has a high visitor average.
