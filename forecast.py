"""Forecast the next 28 days of Wikipedia page views, and check whether a
model beats simple baselines.

    python scripts/download.py && python forecast.py

Rolling-origin evaluation: 12 forecast origins, the first of each month
from 2025-12 to 2026-11. Each forecast uses only data before its origin,
and the model is retrained at every origin. Writes metrics.json.
"""

import json
import pathlib

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = pathlib.Path(__file__).resolve().parent
SEED = 0
H = 28  # forecast horizon in days
ORIGINS = pd.date_range("2025-12-01", "2026-11-01", freq="MS")
LAGS = list(range(H, H + 28)) + [H + 7 * k for k in range(4, 9)] + [364, 365, 371]


def smape(y, f) -> float:
    denom = (np.abs(y) + np.abs(f))
    return float(np.mean(np.where(denom == 0, 0, 2 * np.abs(f - y) / np.maximum(denom, 1e-9))) * 100)


def mase(y, f, history) -> float:
    """Error scaled by a weekly seasonal-naive forecast's in-sample error."""
    scale = np.mean(np.abs(history[7:] - history[:-7]))
    return float(np.mean(np.abs(y - f)) / max(scale, 1e-9))


def baselines(hist: np.ndarray) -> dict[str, np.ndarray]:
    last_week = hist[-7:]
    return {
        "naive_last_value": np.repeat(hist[-1], H),
        "seasonal_naive_weekly": np.tile(last_week, H // 7),
        "median_last_4_weeks_by_weekday": np.tile(
            np.median(hist[-28:].reshape(4, 7), axis=0), H // 7),
        "last_year_same_days": hist[-364:-364 + H] * (hist[-28:].mean() / max(hist[-364 - 28:-364].mean(), 1)),
    }


def features(log_views: pd.Series, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Direct strategy: every lag is at least H days old, so one model
    forecasts all 28 days without feeding predictions back in."""
    df = pd.DataFrame(index=dates)
    for lag in LAGS:
        df[f"lag_{lag}"] = log_views.shift(lag).reindex(dates).to_numpy()
    shifted = log_views.shift(H)
    for w in (7, 28, 91):
        df[f"mean_{w}"] = shifted.rolling(w).mean().reindex(dates).to_numpy()
    df["std_28"] = shifted.rolling(28).std().reindex(dates).to_numpy()
    df["dow"] = dates.day_of_week
    df["doy"] = dates.day_of_year
    df["month"] = dates.month
    return df


def main() -> None:
    raw = pd.read_csv(ROOT / "data" / "pageviews.csv", parse_dates=["date"], date_format="%Y%m%d")
    wide = raw.pivot(index="date", columns="article", values="views").asfreq("D")
    # Articles must have three full years of data before the first origin.
    full = wide.loc[: ORIGINS[0] - pd.Timedelta(days=1)].iloc[-3 * 365:].notna().all()
    wide = wide.loc[:, full].fillna(0)
    log = np.log1p(wide)

    methods = ["naive_last_value", "seasonal_naive_weekly", "median_last_4_weeks_by_weekday",
               "last_year_same_days", "gradient_boosting"]
    scores = {m: {"smape": [], "mase": []} for m in methods}
    per_article_win = []

    for origin in ORIGINS:
        train_end = origin - pd.Timedelta(days=1)
        # One global model across all articles, trained on targets before the origin.
        frames, targets = [], []
        for art in wide.columns:
            s = log[art]
            dates = s.loc[: train_end].index[400:]
            f = features(s.loc[:train_end], dates)
            f["article"] = list(wide.columns).index(art)
            frames.append(f)
            targets.append(s.loc[dates].to_numpy())
        X = pd.concat(frames)
        y = np.concatenate(targets)
        model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05,
                                              categorical_features=["article"],
                                              random_state=SEED).fit(X, y)
        future = pd.date_range(origin, periods=H, freq="D")
        for art in wide.columns:
            s = log[art]
            hist = wide[art].loc[:train_end].to_numpy()
            truth = wide[art].loc[future].to_numpy()
            # Extend the series with NaN so lags into the future are defined;
            # every lag is >= H, so no value after train_end is used.
            ext = pd.concat([s.loc[:train_end], pd.Series(np.nan, index=future)])
            f = features(ext, future)
            f["article"] = list(wide.columns).index(art)
            preds = baselines(hist)
            preds["gradient_boosting"] = np.expm1(model.predict(f)).clip(0)
            for m in methods:
                scores[m]["smape"].append(smape(truth, preds[m]))
                scores[m]["mase"].append(mase(truth, preds[m], hist[-365 * 2:]))
            best_baseline = min(mase(truth, preds[m], hist[-730:]) for m in methods[:-1])
            per_article_win.append(mase(truth, preds["gradient_boosting"], hist[-730:]) < best_baseline)
        print(origin.date(), {m: round(np.mean(v["mase"][-len(wide.columns):]), 3)
                              for m, v in scores.items()}, flush=True)

    results = {
        "setup": {"articles": int(wide.shape[1]), "horizon_days": H,
                  "origins": [str(o.date()) for o in ORIGINS],
                  "forecasts_scored": len(per_article_win)},
        "methods": {m: {"smape_mean": round(float(np.mean(v["smape"])), 2),
                        "mase_mean": round(float(np.mean(v["mase"])), 3),
                        "mase_median": round(float(np.median(v["mase"])), 3)}
                    for m, v in scores.items()},
        "model_beats_every_baseline_share": round(float(np.mean(per_article_win)), 3),
    }
    (ROOT / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
