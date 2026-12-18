"""Web page for the project. It shows what src/app.py returns.

    streamlit run gui.py
"""

from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from src import app

CLUSTER_MODELS = ["KMeans", "Agglomerative", "DBSCAN"]
TRAIN_MODELS = {
    "Regression": ["Linear Regression", "Random Forest", "XGBoost"],
    "Classification": ["Logistic Regression", "KNN", "Decision Tree"],
    "Clustering": ["KMeans", "Agglomerative", "DBSCAN"],
}


def predict_page():
    st.header("Predict one booking")
    with st.form("booking"):
        left, middle, right = st.columns(3)
        with left:
            arrival = st.date_input("Arrival", date(2017, 7, 15))
            lead_time = st.number_input("Booked how many days ahead", 0, 700, 51)
            weekend_nights = st.number_input("Weekend nights", 0, 20, 1)
            week_nights = st.number_input("Week nights", 0, 50, 2)
        with middle:
            adults = st.number_input("Adults", 0, 10, 2)
            children = st.number_input("Children", 0, 10, 0)
            babies = st.number_input("Babies", 0, 10, 0)
            country = st.text_input("Country (three letters)", "PRT", max_chars=3)
        with right:
            segment = st.selectbox("Market segment", list(app.SEGMENT_DEFAULTS))
            customer_type = st.selectbox(
                "Customer type", ["Transient", "Transient-Party", "Contract", "Group"]
            )
            room = st.selectbox("Room type", list("ABCDEFG"))
            meal = st.selectbox("Meal", ["BB", "HB", "FB", "SC"])
        with st.expander("Guest history"):
            repeated = st.checkbox("Repeat guest")
            cancellations = st.number_input("Previous cancellations", 0, 30, 0)
            previous_stays = st.number_input("Previous bookings not cancelled", 0, 80, 0)
        submitted = st.form_submit_button("Predict", type="primary")

    if not submitted:
        return
    if weekend_nights + week_nights < 1 or adults + children + babies < 1:
        st.error("A booking needs at least one night and one guest.")
        return

    booking = app.build_booking(
        arrival,
        segment,
        LeadTime=lead_time,
        StaysInWeekendNights=weekend_nights,
        StaysInWeekNights=week_nights,
        Adults=adults,
        Children=children,
        Babies=babies,
        Country=country.upper(),
        Meal=meal,
        ReservedRoomType=room,
        CustomerType=customer_type,
        IsRepeatedGuest=int(repeated),
        PreviousCancellations=cancellations,
        PreviousBookingsNotCanceled=previous_stays,
    )
    result = app.predict_booking(booking)
    scores = app.selected_model_scores()

    price, cancellation, cluster = st.columns(3)
    with price.container(border=True):
        st.metric("Price per night (ADR)", f"{result['predicted_adr']:.2f}")
        st.caption(f"Tuned XGBoost, off by {scores['mae']:.2f} on average on test data")
    with cancellation.container(border=True):
        st.metric("Cancellation", "Likely" if result["cancelled"] else "Unlikely")
        st.caption(
            f"Tuned Decision Tree, score {result['cancel_probability']:.0%}, "
            f"test ROC-AUC {scores['roc_auc']:.3f}"
        )
    with cluster.container(border=True):
        st.markdown("Cluster")  # st.metric would cut long names short
        st.subheader(app.cluster_name(result["cluster"]), anchor=False)
        st.caption(f"Tuned KMeans, cluster {result['cluster']}")
    if app.outside_data_period(arrival):
        st.warning("The data covers July 2015 to August 2017, so this date is a guess.")


def clusters_page():
    st.header("Clusters")
    model = st.segmented_control("Model", CLUSTER_MODELS, default="KMeans", required=True)
    st.dataframe(app.load_profiles(model), hide_index=True, height="content")
    # Without a width, Streamlit shrinks images to 1460 pixels, which looks blurry.
    st.image(str(app.OUTPUT_DIR / f"clustering_{model.lower()}_full_pca.png"), width=3500)


def results_page():
    st.header("Baseline and tuned results")
    for title, table in app.load_results().items():
        st.subheader(title)
        st.dataframe(table.style.format(precision=3), hide_index=True)

    st.subheader("Every clustering setting we tried")
    model = st.segmented_control("Model", CLUSTER_MODELS, default="KMeans", required=True)
    settings = pd.read_csv(app.OUTPUT_DIR / f"clustering_{model.lower()}_all_settings.csv")
    settings.insert(0, "valid", settings.pop("valid"))
    st.dataframe(settings.sort_values("silhouette", ascending=False), hide_index=True)
    st.caption("Only settings marked valid met our constraints and could be selected.")


def dataset_page():
    st.header("Dataset")
    facts, by_segment, missing = app.summarise_dataset()
    for column, (name, value) in zip(st.columns(len(facts)), facts.items()):
        column.metric(name.split(" (")[0], value)
    st.subheader("By market segment")
    st.dataframe(by_segment.style.format(precision=1), hide_index=True)
    st.subheader("Cancelled bookings by market segment (%)")
    st.bar_chart(
        by_segment,
        x="MarketSegment",
        y="cancelled_pct",
        x_label="",
        y_label="Cancelled (%)",
        horizontal=True,
        sort="-cancelled_pct",
    )
    st.subheader("Missing values")
    st.dataframe(missing, hide_index=True)


def _training_parameters(model):
    if model == "Random Forest":
        depth = st.selectbox("Maximum depth", ["Unlimited", 5, 10, 20, 50])
        return {
            "n_estimators": st.number_input(
                "Number of trees", min_value=1, max_value=2000, value=100
            ),
            "max_depth": None if depth == "Unlimited" else depth,
            "min_samples_split": st.number_input(
                "Minimum samples to split", min_value=2, value=2
            ),
            "min_samples_leaf": st.number_input(
                "Minimum samples per leaf", min_value=1, value=1
            ),
        }
    if model == "XGBoost":
        depth = st.selectbox("Maximum depth", ["Default", 3, 5, 7, 10])
        return {
            "n_estimators": st.number_input(
                "Number of trees", min_value=1, max_value=2000, value=100
            ),
            "max_depth": None if depth == "Default" else depth,
            "learning_rate": st.number_input(
                "Learning rate", min_value=0.001, max_value=1.0, value=0.3
            ),
            "subsample": st.number_input(
                "Row subsample", min_value=0.1, max_value=1.0, value=1.0
            ),
            "colsample_bytree": st.number_input(
                "Column subsample", min_value=0.1, max_value=1.0, value=1.0
            ),
        }
    if model == "Logistic Regression":
        return {
            "C": st.number_input(
                "Regularization strength (C)",
                min_value=0.001,
                value=1.0,
            ),
            "max_iter": st.number_input(
                "Maximum iterations", min_value=100, value=1000
            ),
            "class_weight": st.selectbox(
                "Class weight", ["None", "balanced"]
            ),
        }
    if model == "KNN":
        return {
            "neighbors": st.number_input(
                "Number of neighbors", min_value=1, value=5
            ),
            "weights": st.selectbox("Neighbor weights", ["uniform", "distance"]),
            "distance_metric": st.selectbox(
                "Distance metric", ["euclidean", "manhattan", "minkowski"]
            ),
            "power_parameter": st.number_input(
                "Minkowski power", min_value=1, value=2
            ),
        }
    if model == "Decision Tree":
        depth = st.selectbox("Maximum depth", ["Unlimited", 5, 10, 20, 50])
        return {
            "criterion": st.selectbox(
                "Split criterion", ["gini", "entropy", "log_loss"]
            ),
            "max_depth": None if depth == "Unlimited" else depth,
            "min_samples_split": st.number_input(
                "Minimum samples to split", min_value=2, value=2
            ),
            "min_samples_leaf": st.number_input(
                "Minimum samples per leaf", min_value=1, value=1
            ),
            "class_weight": (
                None
                if st.selectbox(
                    "Class weight", ["None", "balanced"]
                )
                == "None"
                else "balanced"
            ),
        }
    if model == "KMeans":
        return {
            "n_clusters": st.number_input(
                "Number of clusters", min_value=2, value=3
            ),
            "init": st.selectbox("Initialization", ["random", "k-means++"]),
            "n_init": st.number_input(
                "Number of initializations", min_value=1, value=10
            ),
            "max_iter": st.number_input(
                "Maximum iterations", min_value=1, value=300
            ),
            "tol": st.number_input(
                "Convergence tolerance", min_value=0.000001, value=0.0001
            ),
        }
    if model == "Agglomerative":
        linkage = st.selectbox(
            "Linkage", ["ward", "complete", "average", "single"]
        )
        metrics = ["euclidean"] if linkage == "ward" else [
            "euclidean", "manhattan", "cosine"
        ]
        return {
            "n_clusters": st.number_input(
                "Number of clusters", min_value=2, value=3
            ),
            "metric": st.selectbox("Distance metric", metrics),
            "linkage": linkage,
        }
    if model == "DBSCAN":
        return {
            "eps": st.number_input(
                "Neighborhood radius (eps)",
                min_value=0.001,
                value=0.5,
            ),
            "min_samples": st.number_input(
                "Minimum samples", min_value=1, value=5
            ),
            "metric": st.selectbox(
                "Distance metric", ["euclidean", "manhattan", "cosine"]
            ),
        }
    return {}


def _run_training(task, model, name, output_dir, custom, params):
    if task == "Regression" and model == "Linear Regression":
        from src.Regression.linear_regression import train_base_Linear_Regression

        return train_base_Linear_Regression(name, output_dir=output_dir), "lr"
    if task == "Regression" and model == "Random Forest":
        from src.Regression.random_forest_regressor import (
            train_base_Random_Forest_Regressor,
            train_parameterized_Random_Forest_Regressor,
        )

        train = (
            train_parameterized_Random_Forest_Regressor
            if custom
            else train_base_Random_Forest_Regressor
        )
        return (
            train(name, output_dir=output_dir, **(params if custom else {})),
            "rf",
        )
    if task == "Regression" and model == "XGBoost":
        from src.Regression.xgboost_regressor import (
            train_base_XGBoost_Regressor,
            train_parameterized_XGBoost_Regressor,
        )

        train = (
            train_parameterized_XGBoost_Regressor
            if custom
            else train_base_XGBoost_Regressor
        )
        return (
            train(name, output_dir=output_dir, **(params if custom else {})),
            "xgb",
        )
    if task == "Classification" and model == "Logistic Regression":
        from src.Classification.logistic_regression import (
            train_base_Logistic_Regression,
            train_parameterized_Logistic_Regression,
        )

        if custom and params["class_weight"] == "None":
            params["class_weight"] = None
        train = (
            train_parameterized_Logistic_Regression
            if custom
            else train_base_Logistic_Regression
        )
        return (
            train(name, output_dir=output_dir, **(params if custom else {})),
            "logreg",
        )
    if task == "Classification" and model == "KNN":
        from src.Classification.KNN import (
            train_base_KNN,
            train_parameterized_KNN,
        )

        train = train_parameterized_KNN if custom else train_base_KNN
        return (
            train(name, output_dir=output_dir, **(params if custom else {})),
            "knn",
        )
    if task == "Classification" and model == "Decision Tree":
        from src.Classification.decision_tree import (
            train_base_Decision_Tree,
            train_parameterized_Decision_Tree,
        )

        train = (
            train_parameterized_Decision_Tree
            if custom
            else train_base_Decision_Tree
        )
        return (
            train(name, output_dir=output_dir, **(params if custom else {})),
            "dt",
        )
    if task == "Clustering" and model == "KMeans":
        from src.Clustering.Kmeans import (
            train_base_KMeans,
            train_parameterized_KMeans,
        )

        train = train_parameterized_KMeans if custom else train_base_KMeans
        return (
            train(name, output_dir=output_dir, **(params if custom else {})),
            "kmeans",
        )
    if task == "Clustering" and model == "Agglomerative":
        from src.Clustering.agglomerative import (
            train_base_Agglomerative,
            train_parameterized_Agglomerative,
        )

        train = (
            train_parameterized_Agglomerative
            if custom
            else train_base_Agglomerative
        )
        return (
            train(name, output_dir=output_dir, **(params if custom else {})),
            "agglomerative",
        )
    if task == "Clustering" and model == "DBSCAN":
        from src.Clustering.dbscan import (
            train_base_DBSCAN,
            train_parameterized_DBSCAN,
        )

        train = train_parameterized_DBSCAN if custom else train_base_DBSCAN
        return (
            train(name, output_dir=output_dir, **(params if custom else {})),
            "dbscan",
        )
    raise ValueError(f"Unsupported training selection: {task} / {model}")


def train_page():
    st.header("Train a model")
    task = st.selectbox("Task", list(TRAIN_MODELS))
    model = st.selectbox("Model", TRAIN_MODELS[task])
    modes = ["Baseline"] if model == "Linear Regression" else [
        "Baseline", "Customize hyperparameters"
    ]
    mode = st.radio("Training configuration", modes, horizontal=True)
    with st.form("train_model"):
        artifact_folder = st.text_input(
            "Save artifacts to", str(app.ARTIFACT_DIR)
        )
        name = st.text_input("Artifact name", "gui_model")
        params = _training_parameters(model) if mode != "Baseline" else {}
        submitted = st.form_submit_button("Train model", type="primary")

    if not submitted:
        return
    if not name.strip() or Path(name).name != name or name in {".", ".."}:
        st.error("Artifact name must be a non-empty filename without folders.")
        return
    if not artifact_folder.strip():
        st.error("Choose a folder for the trained artifact.")
        return

    output_dir = Path(artifact_folder).expanduser()
    with st.spinner(f"Training {model}..."):
        _, suffix = _run_training(
            task,
            model,
            name.strip(),
            output_dir,
            mode != "Baseline",
            params,
        )
    saved_artifact = output_dir / f"{name.strip()}_{suffix}.joblib"
    st.success(f"Model trained. Artifact saved to: {saved_artifact}")


PAGES = {
    "Predict": predict_page,
    "Train": train_page,
    "Clusters": clusters_page,
    "Results": results_page,
    "Dataset": dataset_page,
}

st.set_page_config(page_title="City Hotel bookings", layout="wide")
st.sidebar.title("City Hotel bookings")
page = st.sidebar.radio("Page", list(PAGES))
try:
    PAGES[page]()
except SystemExit as missing_file:  # app.py's message for a file that isn't there
    st.error(str(missing_file))
