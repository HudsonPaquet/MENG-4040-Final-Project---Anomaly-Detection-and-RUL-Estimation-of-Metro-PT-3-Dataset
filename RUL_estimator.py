from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CSV_PATH_DEFAULT = "MetroPT3(AirCompressor).csv"
AGGREGATION_FREQUENCY = "10min"                                                                     # Window size for resampling raw sensor data
RUL_HORIZON_DAYS = 21                                                                                 # Max lookahead window before an event
RANDOM_STATE = 42
OUTPUT_FOLDER = "RUL_outputs"

FAILURE_EVENTS = [                                                                                    # Documented air-leak/high-stress intervals
    {"event_id": 1, "start": "2020-04-18 00:00:00", "end": "2020-04-18 23:59:00"},
    {"event_id": 2, "start": "2020-05-29 23:30:00", "end": "2020-05-30 06:00:00"},
    {"event_id": 3, "start": "2020-06-05 10:00:00", "end": "2020-06-07 14:30:00"},
    {"event_id": 4, "start": "2020-07-15 14:30:00", "end": "2020-07-15 19:00:00"},
]
TRAIN_EVENT_IDS = [1, 2, 3]
TEST_EVENT_IDS = [4]                                                                                  # Held-out event for evaluation
TREND_LOOKBACK_WINDOWS = 20                                                                           # Trailing window count for temporal features


def add_causal_temporal_features(X, event_ids, lookback=15):
    engineered_parts = []
    for _, block in X.groupby(event_ids, sort=False):                                                 # Group by upcoming event to prevent leakage
        block = block.sort_index().replace([np.inf, -np.inf], np.nan)
        block = block.ffill().bfill().fillna(0.0)                                                     # Impute strictly within event group

        roll_mean = block.rolling(window=lookback, min_periods=1).mean()
        roll_std = block.rolling(window=lookback, min_periods=1).std().fillna(0.0)
        roll_delta = block - roll_mean                                                                # Current value relative to trailing mean

        lagged = block.shift(lookback - 1).fillna(block.iloc[0])                                      # Anchor at earliest available window in block
        roll_slope = (block - lagged) / float(max(lookback - 1, 1))                                   # Per-step change across lookback

        roll_mean.columns = [f"{c}_roll{lookback}_mean" for c in block.columns]
        roll_std.columns = [f"{c}_roll{lookback}_std" for c in block.columns]
        roll_delta.columns = [f"{c}_delta_roll{lookback}" for c in block.columns]
        roll_slope.columns = [f"{c}_slope_roll{lookback}" for c in block.columns]

        engineered_parts.append(
            pd.concat([block, roll_mean, roll_std, roll_delta, roll_slope], axis=1)
        )

    return pd.concat(engineered_parts, axis=0).loc[X.index]                                           # Restore original row ordering


def load_dataset(csv_path):
    print(f"[1/4] Loading dataset from '{csv_path}'...")
    data = pd.read_csv(Path(csv_path), low_memory=False)

    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    data = (
        data.dropna(axis=1, how="all")
        .sort_values("timestamp")
        .drop_duplicates(subset=["timestamp"], keep="last")                                           # Keep latest reading on duplicate timestamps
        .drop(columns=data.columns[0])                                                                # Drop leading CSV index column
        .set_index("timestamp")
    )

    for column in data.columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")                                     # Convert non-numeric entries to NaN

    numeric_columns = data.select_dtypes(include=np.number).columns.tolist()
    data[numeric_columns] = (
        data[numeric_columns].replace([np.inf, -np.inf], np.nan).ffill().bfill()
    )

    print(
        f"      Loaded {len(data):,} rows across {len(numeric_columns)} numeric sensors "
        f"({data.index.min()} to {data.index.max()})."
    )
    return data


def create_time_window_features(data, frequency):
    print(f"[2/4] Aggregating time-window features at '{frequency}'...")
    numeric_columns = data.select_dtypes(include=np.number).columns.tolist()

    features = data[numeric_columns].resample(
        frequency, label="right", closed="right"                                                      # Right-closed window labeled by end time
    ).agg(["mean", "min", "max"])
    features.columns = [f"{sensor}_{stat}" for sensor, stat in features.columns]
    features = features.dropna(how="all").replace([np.inf, -np.inf], np.nan)

    print(f"      Created {len(features):,} windows and {features.shape[1]} base features.")
    return features


def get_events():
    events = pd.DataFrame(FAILURE_EVENTS)
    events["start"] = pd.to_datetime(events["start"])
    events["end"] = pd.to_datetime(events["end"])
    return events


def identify_failure_windows(index):
    result = np.zeros(len(index), dtype=bool)
    for event in get_events().itertuples():
        result |= (index >= event.start) & (index <= event.end)                                        # Mark timestamps inside active event window
    return pd.Series(result, index=index)


def create_rul_dataset(features, horizon_days):
    print(f"[3/4] Building RUL targets (horizon={horizon_days} days)...")
    timestamps = pd.DatetimeIndex(features.index)
    time_values = timestamps.to_numpy(dtype="datetime64[ns]")
    next_event_time = np.full(len(timestamps), np.datetime64("NaT"), dtype="datetime64[ns]")
    next_event_id = np.full(len(timestamps), -1, dtype=int)

    for event in get_events().itertuples():
        mask = (time_values < np.datetime64(event.start)) & (next_event_id == -1)                   # Assign first upcoming event per timestamp
        next_event_time[mask] = np.datetime64(event.start)
        next_event_id[mask] = int(event.event_id)

    labels = pd.DataFrame(index=features.index)
    labels["RUL_hours"] = ((next_event_time - time_values) / np.timedelta64(1, "h")).astype(float)  # Proxy RUL in hours before event start
    labels["event_id"] = next_event_id
    labels["in_failure_window"] = identify_failure_windows(features.index).values

    valid = (                                                                                         # Keep pre-event rows inside horizon only
        (labels["event_id"] > 0)
        & (labels["RUL_hours"] > 0)
        & (labels["RUL_hours"] <= horizon_days * 24)
        & (~labels["in_failure_window"])
    )
    rul_data = labels.loc[valid].copy()
    print(f"      Retained {len(rul_data):,} RUL-labeled windows.")
    return rul_data


def regression_metrics(actual, predicted):
    return {
        "MAE_hours": float(mean_absolute_error(actual, predicted)),
        "RMSE_hours": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)) if len(actual) > 1 else None,
    }


def run_rul_regression(
    features,
    output_folder,
    horizon_days,
    train_event_ids=TRAIN_EVENT_IDS,
    test_event_ids=TEST_EVENT_IDS,
    lookback_windows=TREND_LOOKBACK_WINDOWS,
):
    print("[4/4] Engineering causal temporal features and training RUL models...")
    labels = create_rul_dataset(features, horizon_days)
    if labels.empty:
        raise ValueError("No RUL examples generated. Check failure dates or RUL_HORIZON_DAYS.")

    base_X = features.select_dtypes(include=np.number).loc[labels.index].copy()
    X = add_causal_temporal_features(base_X, event_ids=labels["event_id"], lookback=lookback_windows)
    y = labels["RUL_hours"]

    train_mask = labels["event_id"].isin(train_event_ids)                                             # Split by event ID to avoid cross-event overlap
    test_mask = labels["event_id"].isin(test_event_ids)
    if train_mask.sum() < 10 or test_mask.sum() < 10:
        raise ValueError("Not enough RUL samples for the selected train/test event IDs.")

    X_train, y_train = X.loc[train_mask], y.loc[train_mask]
    X_test, y_test = X.loc[test_mask], y.loc[test_mask]

    print(
        f"      Train rows: {len(X_train):,} (events {train_event_ids}) | "
        f"Test rows: {len(X_test):,} (events {test_event_ids}) | "
        f"Features: {X.shape[1]} (lookback={lookback_windows})"
    )

    models = {
        "Linear Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ]),
        "Random Forest": RandomForestRegressor(
            n_estimators=250,
            min_samples_leaf=3,
            max_features="sqrt",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    try:
        from xgboost import XGBRegressor                                                                # Optional XGBoost dependency

        models["XGBoost"] = XGBRegressor(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    except ImportError:
        print("      XGBoost not installed; skipping.")

    predictions = pd.DataFrame(index=X_test.index)
    predictions["actual_RUL_hours"] = y_test
    predictions["event_id"] = labels.loc[test_mask, "event_id"]

    for model_name, model in models.items():
        print(f"      Training {model_name}...")
        model.fit(X_train, y_train)
        predicted = np.maximum(model.predict(X_test), 0.0)                                            # Clamp predicted RUL at zero
        predictions[f"{model_name}_prediction"] = predicted

        scores = regression_metrics(y_test, predicted)
        r2_str = f"{scores['R2']:.3f}" if scores["R2"] is not None else "N/A"
        print(
            f"      -> {model_name}: MAE={scores['MAE_hours']:.3f}h, "
            f"RMSE={scores['RMSE_hours']:.3f}h, R2={r2_str}"
        )

    predictions = predictions.sort_index()
    predictions.to_csv(Path(output_folder) / "rul_predictions.csv")
    print("      Saved rul_predictions.csv")

    for model_name in models:                                                                          # Save separate prediction plot per model
        safe_slug = model_name.lower().replace(" ", "_").replace("-", "_")
        plot_path = Path(output_folder) / f"rul_predictions_{safe_slug}.png"

        plt.figure(figsize=(15, 5))
        plt.plot(
            predictions.index,
            predictions["actual_RUL_hours"],
            label="Actual proxy RUL",
            linewidth=1.8,
            color="black",
        )
        plt.plot(
            predictions.index,
            predictions[f"{model_name}_prediction"],
            label=f"{model_name} prediction",
            alpha=0.85,
            linewidth=1.2,
        )
        plt.title(f"RUL Regression ({model_name}) — Held-out Documented Events")
        plt.xlabel("Timestamp")
        plt.ylabel("Hours until next documented failure start")
        plt.legend()
        plt.tight_layout()
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"      Saved {plot_path.name}")


def main():                                                                                         # Run full pipeline end-to-end
    csv_path = input("Press Enter to start (or paste CSV path): ").strip() or CSV_PATH_DEFAULT
    output_folder = Path(OUTPUT_FOLDER)
    output_folder.mkdir(parents=True, exist_ok=True)

    raw_data = load_dataset(csv_path)
    raw_data.describe().T.to_csv(output_folder / "sensor_summary.csv")
    print("      Saved sensor_summary.csv")

    features = create_time_window_features(raw_data, AGGREGATION_FREQUENCY)
    feature_file = output_folder / f"engineered_features_{AGGREGATION_FREQUENCY}.csv"
    features.to_csv(feature_file)
    print(f"      Saved {feature_file.name}")

    run_rul_regression(features, output_folder, RUL_HORIZON_DAYS)

    print(f"\nDone. Outputs written to: {output_folder.resolve()}")


if __name__ == "__main__":
    main()
