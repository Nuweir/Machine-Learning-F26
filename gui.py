"""Web page for the project. It shows what src/app.py returns.

    streamlit run gui.py
"""

from datetime import date

import pandas as pd
import streamlit as st

from src import app

CLUSTER_MODELS = ["KMeans", "Agglomerative", "DBSCAN"]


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


PAGES = {
    "Predict": predict_page,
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
