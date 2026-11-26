"""DoorDash delivery duration prediction.

Predicts total delivery time (order created -> delivered, in seconds) from
order, store and marketplace supply/demand features. Uses a time-based split
so the model is always evaluated on orders that happen after its training data.
"""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import make_column_transformer

SEED = 42


def load_and_clean(path="historical_data.csv"):
    df = pd.read_csv(path, parse_dates=["created_at", "actual_delivery_time"])
    n_raw = len(df)
    df["duration"] = (df["actual_delivery_time"] - df["created_at"]).dt.total_seconds()
    df = df.dropna(subset=["duration"])

    # A few orders are logged in 2014 or take days; treat as data errors.
    df = df[(df["created_at"] >= "2015-01-01") & (df["duration"].between(300, 3 * 3600))]
    # Negative counts/prices are logging errors.
    for c in ["total_onshift_dashers", "total_busy_dashers", "total_outstanding_orders",
              "min_item_price", "subtotal"]:
        df = df[~(df[c] < 0)]
    print(f"rows: raw={n_raw:,}  clean={len(df):,}")
    return df.sort_values("created_at").reset_index(drop=True)


def add_features(df):
    df = df.copy()
    # created_at is UTC; most markets are US Pacific, so shift to local-ish hour.
    local = df["created_at"] - pd.Timedelta(hours=8)
    df["hour"] = local.dt.hour
    df["dayofweek"] = local.dt.day_of_week
    on = df["total_onshift_dashers"]
    df["busy_ratio"] = df["total_busy_dashers"] / on.where(on > 0)
    df["outstanding_per_dasher"] = df["total_outstanding_orders"] / on.where(on > 0)
    df["free_dashers"] = on - df["total_busy_dashers"]
    df["avg_item_price"] = df["subtotal"] / df["total_items"].where(df["total_items"] > 0)
    df["est_non_prep_duration"] = (df["estimated_order_place_duration"]
                                   + df["estimated_store_to_consumer_driving_duration"])
    df["store_primary_category"] = df["store_primary_category"].fillna("unknown")
    for c in ["market_id", "order_protocol"]:
        df[c] = df[c].fillna(-1).astype(int)
    return df


def add_store_encoding(train, other, k=20):
    """Smoothed mean duration per store, fit on training rows only (no leakage)."""
    g = train.groupby("store_id")["duration"].agg(["mean", "count"])
    prior = train["duration"].mean()
    enc = (g["mean"] * g["count"] + prior * k) / (g["count"] + k)
    return [d.assign(store_mean_duration=d["store_id"].map(enc).fillna(prior),
                     store_order_count=d["store_id"].map(g["count"]).fillna(0))
            for d in (train, other)]


NUM = ["total_items", "subtotal", "num_distinct_items", "min_item_price", "max_item_price",
       "total_onshift_dashers", "total_busy_dashers", "total_outstanding_orders",
       "estimated_order_place_duration", "estimated_store_to_consumer_driving_duration",
       "busy_ratio", "outstanding_per_dasher", "free_dashers", "avg_item_price",
       "est_non_prep_duration", "store_mean_duration", "store_order_count", "hour", "dayofweek"]
CAT = ["market_id", "order_protocol", "store_primary_category"]


def metrics(y, p):
    err = np.abs(y - p)
    return {"RMSE_min": mean_squared_error(y, p) ** 0.5 / 60,
            "MAE_min": mean_absolute_error(y, p) / 60,
            "within_10min_pct": float((err <= 600).mean() * 100)}


def main():
    df = add_features(load_and_clean())
    cut = int(len(df) * 0.8)
    train, test = df.iloc[:cut], df.iloc[cut:]
    print(f"train: {train.created_at.min():%Y-%m-%d} to {train.created_at.max():%Y-%m-%d} ({len(train):,})")
    print(f"test : {test.created_at.min():%Y-%m-%d} to {test.created_at.max():%Y-%m-%d} ({len(test):,})")

    # Hold out the last 10% of train for early stopping.
    vcut = int(len(train) * 0.9)
    fit, val = train.iloc[:vcut], train.iloc[vcut:]
    fit, val = add_store_encoding(fit, val)
    train_enc, test = add_store_encoding(train, test)
    y_test = test["duration"].values
    results = {}

    # 1) Baseline: training-set mean duration.
    results["Baseline (historical mean)"] = metrics(y_test, np.full(len(test), train["duration"].mean()))

    # 2) Ridge regression on the same features.
    X_lin = lambda d: d[NUM + CAT].fillna(0)
    ridge = make_pipeline(
        make_column_transformer((StandardScaler(), NUM),
                                (OneHotEncoder(handle_unknown="ignore"), CAT)),
        Ridge(alpha=1.0))
    ridge.fit(X_lin(train_enc), train_enc["duration"])
    results["Ridge regression"] = metrics(y_test, ridge.predict(X_lin(test)))

    # 3) LightGBM.
    def X_gbm(d):
        X = d[NUM + CAT].copy()
        X["store_primary_category"] = X["store_primary_category"].astype(
            pd.CategoricalDtype(sorted(df["store_primary_category"].unique())))
        return X
    params = dict(objective="regression", learning_rate=0.03, num_leaves=63,
                  min_child_samples=50, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.8, reg_lambda=1.0, n_estimators=5000,
                  random_state=SEED, verbose=-1)
    es = lgb.LGBMRegressor(**params).fit(
        X_gbm(fit), fit["duration"], eval_X=X_gbm(val), eval_y=val["duration"],
        callbacks=[lgb.early_stopping(100, verbose=False)])
    best_iter = es.best_iteration_
    gbm = lgb.LGBMRegressor(**{**params, "n_estimators": best_iter}).fit(
        X_gbm(train_enc), train_enc["duration"])
    p_gbm = gbm.predict(X_gbm(test))
    results["LightGBM"] = metrics(y_test, p_gbm)

    res = pd.DataFrame(results).T.round(2)
    base = res.loc["Baseline (historical mean)", "RMSE_min"]
    res["RMSE_vs_baseline_pct"] = ((base - res["RMSE_min"]) / base * 100).round(1)
    print(f"\nLightGBM best iteration: {best_iter}\n")
    print(res.to_string())

    imp = (pd.Series(gbm.booster_.feature_importance("gain"), index=X_gbm(test).columns)
           .sort_values(ascending=False))
    imp_pct = (imp / imp.sum() * 100).round(1).head(8)
    print("\nTop features (% of total gain):\n" + imp_pct.to_string())

    t = test.assign(abs_err_min=np.abs(y_test - p_gbm) / 60)
    by_hour = t.groupby("hour")["abs_err_min"].agg(["mean", "count"]).round(2)
    by_hour = by_hour[by_hour["count"] >= 500]
    print("\nLightGBM MAE by local hour (min):\n" + by_hour.to_string())
    by_load = t.groupby(pd.qcut(t["outstanding_per_dasher"], 4, duplicates="drop"),
                        observed=True)["abs_err_min"].mean().round(2)
    print("\nLightGBM MAE by outstanding orders per dasher quartile (min):\n" + by_load.to_string())

    json.dump({"n_train": len(train), "n_test": len(test), "best_iter": int(best_iter),
               "results": res.to_dict(orient="index"),
               "top_features_pct": imp_pct.to_dict()},
              open("results.json", "w"), indent=2, default=str)


if __name__ == "__main__":
    main()
