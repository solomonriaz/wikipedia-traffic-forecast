# wikipedia-traffic-forecast

[![tests](https://github.com/solomonriaz/wikipedia-traffic-forecast/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/wikipedia-traffic-forecast/actions/workflows/tests.yml)

Forecasting the next 28 days of daily page views for English Wikipedia
articles, with a gradient-boosted model compared against four baselines.
The model wins on average, mostly by avoiding big misses. On a typical
article, a baseline you can write in one line does better.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.svg">
  <img src="assets/results-light.svg" alt="The model has the lowest average error. repeat the last value 22.7; median of the last 4 weeks 21.5; repeat last week 21.0; same days last year 19.8; gradient boosting 17.8">
</picture>

## Setup

- **Data:** daily human page views (bots excluded) for 60 English
  Wikipedia articles, 2016-01-01 to 2026-11-30, from the Wikimedia REST
  API. The articles mix steady reference topics, seasonal ones (holidays,
  sports events) and fast-moving tech topics. 57 have three full years of
  history before the first forecast and are scored.
- **Evaluation:** rolling origin. A 28-day forecast is made on the first
  of each month from December 2025 to November 2026 (12 origins × 57
  articles = 684 forecasts). The model is retrained at each origin on data
  before it only.
- **Model:** one global `HistGradientBoostingRegressor` on log views across
  all articles. Features are lags of at least 28 days (so no forecast
  feeds on its own predictions), rolling means, a one-year lag, day of
  week and day of year.
- **Metrics:** sMAPE, and MASE, which scales each forecast's error by a
  weekly seasonal-naive forecast's error on that article's last two
  years. Below 1 means better than that yardstick.

## Results

From `metrics.json`, written by `python forecast.py`.

| Method | sMAPE (mean) | MASE (mean) | MASE (median) |
|---|---:|---:|---:|
| Last value repeated | 22.67 | 1.574 | 0.752 |
| Last week repeated | 21.04 | 1.281 | 0.670 |
| **Median of last 4 weeks, by weekday** | 21.53 | 1.059 | **0.629** |
| Same days last year, rescaled | 19.84 | 1.137 | 0.733 |
| **Gradient boosting** | **17.84** | **0.975** | 0.702 |

- **On average the model wins.** It has the lowest mean sMAPE and the only
  mean MASE below 1. Its advantage is on articles whose traffic moves:
  seasonal peaks and shifting trends, where repeating recent weeks
  fails badly.
- **On a typical article it loses.** The median MASE is best for "median
  of the last four weeks, by weekday" (0.629 vs 0.702). For a steady
  article that robust baseline is hard to beat.
- The model beats **every** baseline on the same forecast only 20.8% of
  the time.

So a practical system would route steady articles to the cheap baseline
and keep the model for seasonal and trending ones, or blend the two. That
is not tested here: choosing it from these results would tune on the test
set.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install pytest && pytest -q   # unit tests, no data needed
python scripts/download.py   # 60 API calls, about a minute
python forecast.py           # writes metrics.json
```

## Limitations

- **60 hand-picked articles.** The list is fixed in `scripts/download.py`
  for reproducibility, but it is not a random sample of Wikipedia.
- **Breaking news is unpredictable** from past views alone. No model here
  can see a spike coming before it starts.
- **No prediction intervals.** Only point forecasts are scored.
- **One year of origins.** Results from other years may differ.

## Data

Wikimedia Pageviews API (`/metrics/pageviews/per-article`, agent type
`user`). Wikimedia releases page-view data under CC0. Downloaded by the
script, not included here.

## License

MIT.
