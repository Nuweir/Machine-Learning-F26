import pytest

from src import app

testing = pytest.importorskip("streamlit.testing.v1")


@pytest.fixture
def page():
    return testing.AppTest.from_file(str(app.ROOT / "gui.py"), default_timeout=60).run()


@pytest.mark.parametrize("name", ["Predict", "Clusters", "Results", "Dataset"])
def test_every_page_opens(page, name):
    page.sidebar.radio[0].set_value(name).run()
    assert not page.exception
    assert not page.error


def test_predict_button_shows_a_price(page):
    if not (app.ARTIFACT_DIR / "best_regression_model.joblib").exists():
        pytest.skip("models not generated locally")
    page.button[0].click().run()
    assert not page.exception
    assert float(page.metric[0].value) > 0
