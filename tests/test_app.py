from datetime import date

import pytest

from src import app
from src.model_data import default_cleaned

DETAILS = {
    "LeadTime": 51,
    "StaysInWeekendNights": 1,
    "StaysInWeekNights": 2,
    "Adults": 2,
    "Children": 0,
    "Babies": 0,
    "Country": "PRT",
    "Meal": "BB",
    "ReservedRoomType": "A",
    "CustomerType": "Transient",
    "IsRepeatedGuest": 0,
    "PreviousCancellations": 0,
    "PreviousBookingsNotCanceled": 0,
}


def test_week_number_matches_the_dataset():
    columns = ["ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateDayOfMonth", "ArrivalDateWeekNumber"]
    dates = default_cleaned()[columns].drop_duplicates()
    for year, month, day, week in dates.itertuples(index=False):
        arrival = date(year, app.pd.to_datetime(month, format="%B").month, day)
        assert app.week_number(arrival) == week


def test_every_segment_gives_a_valid_prediction():
    for name in ("best_regression_model", "best_classification_model", "tuned_kmeans"):
        if not (app.ARTIFACT_DIR / f"{name}.joblib").exists():
            pytest.skip(f"{name}.joblib not generated locally")

    for segment in app.SEGMENT_DEFAULTS:
        booking = app.build_booking(date(2017, 7, 15), segment, **DETAILS)
        result = app.predict_booking(booking)
        assert 0 < result["predicted_adr"] < 510
        assert 0 <= result["cancel_probability"] <= 1
        assert 0 <= result["cluster"] <= 10


def test_missing_file_says_how_to_create_it(tmp_path):
    with pytest.raises(SystemExit, match="python main.py tune"):
        app.require(tmp_path / "tuned_kmeans.joblib")
