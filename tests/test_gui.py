import pytest

from src import app

testing = pytest.importorskip("streamlit.testing.v1")


@pytest.fixture
def page():
    return testing.AppTest.from_file(str(app.ROOT / "gui.py"), default_timeout=60).run()


@pytest.mark.parametrize(
    "name", ["Predict", "Clusters", "Results", "Dataset", "Train"]
)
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


def test_training_saves_artifact_to_selected_folder(tmp_path, monkeypatch):
    from src.Regression import linear_regression

    class StubPipeline:
        def predict(self, features):
            return [1] * len(features)

    monkeypatch.setattr(
        linear_regression,
        "prepare_splits",
        lambda *args: (([0], [1], None), ([0], [1], None), None),
    )
    monkeypatch.setattr(
        linear_regression,
        "build_model_pipeline",
        lambda *args, **kwargs: StubPipeline(),
    )
    monkeypatch.setattr(
        linear_regression, "fit_model", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        linear_regression,
        "show_validation_results",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        linear_regression, "dump", lambda pipeline, path: path.write_bytes(b"artifact")
    )

    linear_regression.train_base_Linear_Regression(
        "custom", output_dir=tmp_path / "chosen"
    )

    assert (tmp_path / "chosen" / "custom_lr.joblib").is_file()
