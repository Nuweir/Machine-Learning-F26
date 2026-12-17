"""What the app's commands do. main.py only reads the arguments.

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


def cluster_name(cluster):
    profiles = pd.read_csv(require(OUTPUT_DIR / "clustering_profiles.csv"))
    match = (profiles["model"] == "KMeans") & (profiles["cluster"] == cluster)
    return profiles.loc[match, "name"].iloc[0]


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


def show(title, table, decimals=3):
    print(f"\n{title}\n{'-' * len(title)}")
    print(table.to_string(index=False, float_format=lambda value: f"{value:.{decimals}f}"))


def analyze():
    bookings = default_cleaned()
    nights = bookings["StaysInWeekendNights"] + bookings["StaysInWeekNights"]
    print(f"Bookings after cleaning: {len(bookings):,}")
    print(f"Cancelled: {bookings['IsCanceled'].mean():.1%}")
    print(f"Median ADR (average daily rate): {bookings['ADR'].median():.2f}")
    print(f"Median lead time: {bookings['LeadTime'].median():.0f} days")
    print(f"Average stay: {nights.mean():.1f} nights")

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
    show("By market segment", by_segment, decimals=1)

    missing = bookings.isna().sum()
    missing = missing[missing > 0].rename_axis("column").reset_index(name="missing")
    show("Missing values", missing)


def show_results():
    for title, table in load_results().items():
        show(title, table)


def show_clusters(model):
    profiles = pd.read_csv(require(OUTPUT_DIR / "clustering_profiles.csv"))
    profiles = profiles[profiles["model"] == model].drop(columns="model")
    show(f"{model} clusters", profiles, decimals=1)
    print(f"\n2D map: outputs/clustering_{model.lower()}_full_pca.png")


def show_prediction(arrival, segment, adr=None, **details):
    booking = build_booking(arrival, segment, **details)
    result = predict_booking(booking, adr)
    scores = load_results()
    regression = scores["Regression (ADR)"].set_index("Model").loc["XGBoost Optuna"]
    classification = scores["Classification (IsCanceled)"]
    tree = classification[
        (classification["model"] == "Decision Tree") & (classification["variant"] == "tuned")
    ].iloc[0]

    answer = "likely to cancel" if result["cancelled"] else "likely to show up"
    print(f"Predicted ADR:  {result['predicted_adr']:.2f} per night")
    print(f"                tuned XGBoost, off by {regression['MAE']:.2f} on average (test data)")
    print(f"Cancellation:   {answer} (model score {result['cancel_probability']:.0%})")
    print(f"                tuned Decision Tree, test ROC-AUC {tree['roc_auc']:.3f}")
    print(f"Cluster:        {result['cluster']}, {cluster_name(result['cluster'])}")
    print("                tuned KMeans")
    if not date(2015, 7, 1) <= arrival <= date(2017, 8, 31):
        print("Note: the data covers July 2015 to August 2017, so this date is a guess.")
