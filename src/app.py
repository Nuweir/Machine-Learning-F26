"""What the app does. main.py (commands) and gui.py (web page) both use this.

Everything here uses models and results that are already saved, so nothing
is retrained.
"""

from datetime import date
from pathlib import Path

import pandas as pd

from src.model_data import default_cleaned, load_model

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts"
OUTPUT_DIR = ROOT / "outputs"

# Where each saved file comes from, shown when it is missing.
HOW_TO_CREATE = {
    "best_regression_model.joblib": "python src/Regression/record_regression_benchmarks.py",
    "best_classification_model.joblib": "python main.py tune --task classification",
    "tuned_kmeans.joblib": "python main.py tune --task clustering --model kmeans",
    "clustering_all_models_baseline_vs_tuned.csv": "python -m src.tuning.clustering.report",
    "clustering_profiles.csv": "python -m src.tuning.clustering.report",
}

# The usual sales channel, agent and company for each market segment.
# The models only use whether there is a company, not which one.
NONE = float("nan")
SEGMENT_DEFAULTS = {
    "Online TA": ("TA/TO", 9, NONE),
    "Offline TA/TO": ("TA/TO", 28, NONE),
    "Direct": ("Direct", 14, NONE),
    "Groups": ("TA/TO", 1, NONE),
    "Corporate": ("Corporate", NONE, 40),
    "Complementary": ("Direct", NONE, NONE),
    "Aviation": ("Corporate", NONE, 40),
}


def require(path):
    """Return the path, or stop with the command that creates the file."""
    if not path.exists():
        raise SystemExit(f"Missing {path.name}. Create it with:\n  {HOW_TO_CREATE[path.name]}")
    return path


def week_number(day):
    """The dataset counts weeks from 1 January, and a new one starts each Sunday."""
    january_first = day.replace(month=1, day=1)
    days_before_first = (january_first.weekday() + 1) % 7
    return ((day - january_first).days + days_before_first) // 7 + 1


def build_booking(arrival, segment, **details):
    """Turn what the user typed into one row with the dataset's columns."""
    channel, agent, company = SEGMENT_DEFAULTS[segment]
    return pd.DataFrame(
        [
            {
                "ArrivalDateYear": arrival.year,
                "ArrivalDateMonth": arrival.strftime("%B"),
                "ArrivalDateWeekNumber": week_number(arrival),
                "ArrivalDateDayOfMonth": arrival.day,
                "MarketSegment": segment,
                "DistributionChannel": channel,
                "Agent": agent,
                "Company": company,
                "DepositType": "No Deposit",
                **details,
            }
        ]
    )


def predict_booking(booking, adr=None):
    """Predict the price, the cancellation risk and the cluster of one booking."""
    regression = load_model(require(ARTIFACT_DIR / "best_regression_model.joblib"))
    classification = load_model(require(ARTIFACT_DIR / "best_classification_model.joblib"))
    kmeans = load_model(require(ARTIFACT_DIR / "tuned_kmeans.joblib"))

    predicted_adr = float(regression.predict(booking)[0])
    # Clustering needs a price, so use the predicted one if none was given.
    with_price = booking.assign(ADR=predicted_adr if adr is None else adr)
    return {
        "predicted_adr": predicted_adr,
        "cancel_probability": float(classification.predict_proba(booking)[0, 1]),
        "cancelled": bool(classification.predict(booking)[0]),
        "cluster": int(kmeans.predict(with_price)[0]),
    }


def load_profiles(model):
    """One row per cluster of the given model."""
    profiles = pd.read_csv(require(OUTPUT_DIR / "clustering_profiles.csv"))
    return profiles[profiles["model"] == model].drop(columns="model")


def cluster_name(cluster):
    return load_profiles("KMeans").set_index("cluster").loc[cluster, "name"]


def load_results():
    """Baseline and tuned test scores for each task, from the saved tables."""
    regression_path = OUTPUT_DIR / "regression_results.csv"
    if not regression_path.exists():
        regression_path = ROOT / "src" / "Regression" / "regression_results.csv"
    regression = pd.read_csv(regression_path)
    regression = regression[regression["Split"] == "Final test"]

    classification = pd.read_csv(OUTPUT_DIR / "classification_tuning_results.csv")
    classification = classification[classification["split"] == "test"]

    clustering = pd.read_csv(require(OUTPUT_DIR / "clustering_all_models_baseline_vs_tuned.csv"))
    return {
        "Regression (ADR)": regression[["Model", "MAE", "RMSE", "R2"]],
        "Classification (IsCanceled)": classification[
            ["model", "variant", "accuracy", "f1", "roc_auc"]
        ],
        "Clustering": clustering[
            ["model", "variant", "settings", "silhouette", "davies_bouldin", "n_clusters_found"]
        ],
    }


def selected_model_scores():
    """Test scores of the two supervised models the app predicts with."""
    results = load_results()
    regression = results["Regression (ADR)"].set_index("Model")
    classification = results["Classification (IsCanceled)"].set_index(["model", "variant"])
    return {
        "mae": regression.loc["XGBoost Optuna", "MAE"],
        "roc_auc": classification.loc[("Decision Tree", "tuned"), "roc_auc"],
    }


def outside_data_period(arrival):
    return not date(2015, 7, 1) <= arrival <= date(2017, 8, 31)


def summarise_dataset():
    """Return headline facts, a table by market segment, and missing values."""
    bookings = default_cleaned()
    nights = bookings["StaysInWeekendNights"] + bookings["StaysInWeekNights"]
    facts = {
        "Bookings after cleaning": f"{len(bookings):,}",
        "Cancelled": f"{bookings['IsCanceled'].mean():.1%}",
        "Median ADR (average daily rate)": f"{bookings['ADR'].median():.2f}",
        "Median lead time": f"{bookings['LeadTime'].median():.0f} days",
        "Average stay": f"{nights.mean():.1f} nights",
    }
    by_segment = (
        bookings.groupby("MarketSegment")
        .agg(
            bookings=("ADR", "size"),
            cancelled_pct=("IsCanceled", lambda column: 100 * column.mean()),
            median_adr=("ADR", "median"),
        )
        .sort_values("bookings", ascending=False)
        .reset_index()
    )
    missing = bookings.isna().sum()
    missing = missing[missing > 0].rename_axis("column").reset_index(name="missing")
    return facts, by_segment, missing


# Everything below prints for the command line.


def show(title, table, decimals=3):
    print(f"\n{title}\n{'-' * len(title)}")
    print(table.to_string(index=False, float_format=lambda value: f"{value:.{decimals}f}"))


def analyze():
    facts, by_segment, missing = summarise_dataset()
    for name, value in facts.items():
        print(f"{name}: {value}")
    show("By market segment", by_segment, decimals=1)
    show("Missing values", missing)


def show_results():
    for title, table in load_results().items():
        show(title, table)


def show_clusters(model):
    show(f"{model} clusters", load_profiles(model), decimals=1)
    print(f"\n2D map: outputs/clustering_{model.lower()}_full_pca.png")


def show_prediction(arrival, segment, adr=None, **details):
    result = predict_booking(build_booking(arrival, segment, **details), adr)
    scores = selected_model_scores()
    answer = "likely to cancel" if result["cancelled"] else "likely to show up"
    print(f"Predicted ADR:  {result['predicted_adr']:.2f} per night")
    print(f"                tuned XGBoost, off by {scores['mae']:.2f} on average (test data)")
    print(f"Cancellation:   {answer} (model score {result['cancel_probability']:.0%})")
    print(f"                tuned Decision Tree, test ROC-AUC {scores['roc_auc']:.3f}")
    print(f"Cluster:        {result['cluster']}, {cluster_name(result['cluster'])}")
    print("                tuned KMeans")
    if outside_data_period(arrival):
        print("Note: the data covers July 2015 to August 2017, so this date is a guess.")
