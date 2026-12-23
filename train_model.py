import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE = Path(__file__).parent
CATEGORICAL = ["brand", "model", "fuel", "seller_type", "transmission", "owner"]
NUMERIC = ["year", "km_driven", "mileage", "engine", "max_power", "seats"]
FEATURES = CATEGORICAL + NUMERIC
TARGET = "selling_price"  # already in rupees
LUXURY = ["Audi", "BMW", "Mercedes-Benz", "Jaguar", "Volvo", "Land Rover", "Lexus"]


def split_name(name):
    """'Mahindra Thar CRDe' -> ('Mahindra', 'Thar')."""
    words = name.split()
    size = 1
    if words[0] == "Land":
        words = ["Land Rover"] + words[2:]
    brand, rest = words[0], words[1:]
    if len(rest) > 1 and (rest[1] in ("Series", "R", "Dzire") or rest[0] in ("Grand", "New")):
        size = 2
    return brand, " ".join(rest[:size])


def clean_data(raw):
    """Return (cleaned rows, summary of what was removed)."""
    report = {"raw_rows": len(raw)}
    df = raw.drop_duplicates().copy()
    report["duplicates_removed"] = len(raw) - len(df)
    df[["brand", "model"]] = [split_name(n) for n in df["name"]]
    for col in ("mileage", "engine", "max_power"):
        number = pd.to_numeric(df[col].astype(str).str.extract(r"([0-9.]+)")[0], errors="coerce")
        df[col] = number.where(number > 0)
    report["missing_specs"] = int(df[["mileage", "engine", "max_power", "seats"]].isna().any(axis=1).sum())
    before = len(df)
    df = df[(df[TARGET] > 0) & (df["km_driven"] >= 0) & df["year"].between(1980, 2026)]
    report["invalid_rows_removed"] = before - len(df)
    report["clean_rows"] = len(df)
    return df[FEATURES + [TARGET]].reset_index(drop=True), report


def build_pipeline():
    prep = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
         ("num", SimpleImputer(strategy="median"), NUMERIC)])
    forest = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=42, n_jobs=-1)
    # Prices span a huge range, so the forest learns the logarithm of the price.
    return TransformedTargetRegressor(Pipeline([("prep", prep), ("model", forest)]),
                                      func=np.log, inverse_func=np.exp)


def options(df):
    """Dropdown choices, allowed ranges and typical specs per car."""
    specs = df.groupby(["brand", "model"])[["mileage", "engine", "max_power", "seats"]].median()
    specs = specs.fillna(df[specs.columns].median())
    cars = {}
    for (brand, model), row in specs.iterrows():
        cars.setdefault(brand, {})[model] = row.round(2).to_dict()
    return {"cars": cars,
            **{c: sorted(df[c].unique().tolist()) for c in CATEGORICAL[2:]},
            "ranges": {c: [df[c].min().item(), df[c].max().item()] for c in NUMERIC}}


def main():
    df, report = clean_data(pd.read_csv(BASE / "dataset" / "cars.csv"))
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=0.2, random_state=42)
    model = build_pipeline().fit(X_train, y_train)
    pred = model.predict(X_test)
    mse = mean_squared_error(y_test, pred)
    cv = cross_val_score(build_pipeline(), X_train, y_train, scoring="r2",
                         cv=KFold(5, shuffle=True, random_state=42))
    importance = permutation_importance(model, X_test, y_test, n_repeats=5, random_state=42)

    metrics = {
        "mae": mean_absolute_error(y_test, pred), "mse": mse, "rmse": float(np.sqrt(mse)),
        "r2": r2_score(y_test, pred), "cv_r2_mean": cv.mean(), "cv_r2_std": cv.std(),
        "train_rows": len(X_train), "test_rows": len(X_test), "cleaning": report,
        "actual": y_test.tolist(), "predicted": pred.tolist(),
        "importance": dict(zip(FEATURES, importance.importances_mean.tolist())),
        "options": options(df),
    }
    luxury = X_test["brand"].isin(LUXURY).to_numpy()
    metrics["luxury_test_rows"] = int(luxury.sum())
    metrics["luxury_mae"] = mean_absolute_error(y_test[luxury], pred[luxury])
    (BASE / "models").mkdir(exist_ok=True)
    joblib.dump(model, BASE / "models" / "car_price_model.pkl", compress=3)
    df.to_csv(BASE / "models" / "listings.csv", index=False)
    (BASE / "models" / "model_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(report)
    for key in ("mae", "mse", "rmse", "r2", "cv_r2_mean", "cv_r2_std", "luxury_mae", "luxury_test_rows"):
        print(f"{key}: {metrics[key]:.4f}")


if __name__ == "__main__":
    main()
