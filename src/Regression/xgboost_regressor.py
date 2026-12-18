import sys
from pathlib import Path

from joblib import dump
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model_data import (  # noqa: E402
    build_model_pipeline,
    fit_model,
    prepare_splits,
)
from src.preprocessing.pipeline import JUDGMENT_COLUMNS  # noqa: E402
from src.Regression.general_regression_functions import (  # noqa: E402
    show_validation_results,
)

current_dir = Path(__file__).resolve().parent
artifact_dir = current_dir.resolve().parents[1] / "artifacts"


def train_base_XGBoost_Regressor(
    name, duplicate_weight=0.0, extended=False, output_dir=None
):
    include_judgment = (
        tuple(JUDGMENT_COLUMNS["regression"]) if extended else ()
    )
    return _train_xgboost_regressor(
        name,
        XGBRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1,
            objective="reg:squarederror",
        ),
        duplicate_weight,
        include_judgment,
        output_dir,
    )


def train_parameterized_XGBoost_Regressor(
    name,
    n_estimators=100,
    max_depth=None,
    learning_rate=0.3,
    subsample=1.0,
    colsample_bytree=1.0,
    random_state=42,
    duplicate_weight=0.0,
    extended=False,
    output_dir=None,
):
    include_judgment = (
        tuple(JUDGMENT_COLUMNS["regression"]) if extended else ()
    )
    regressor = XGBRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        random_state=random_state,
        n_jobs=-1,
        objective="reg:squarederror",
    )
    return _train_xgboost_regressor(
        name, regressor, duplicate_weight, include_judgment, output_dir
    )


def _train_xgboost_regressor(
    name, regressor, duplicate_weight, include_judgment=(), output_dir=None
):
    train, val, _ = prepare_splits("regression", duplicate_weight)
    X_train, y_train, w_train = train
    X_val, y_val, _ = val

    pipeline = build_model_pipeline(
        "regression",
        regressor,
        include_judgment=include_judgment,
    )
    fit_model(
        pipeline,
        X_train,
        y_train,
        w_train if duplicate_weight else None,
    )

    y_pred = pipeline.predict(X_val)
    show_validation_results(
        pipeline,
        y_val,
        y_pred,
        X_train,
        y_train,
        5,
        model_label="XGBRegressor",
    )

    save_dir = Path(output_dir) if output_dir is not None else artifact_dir
    save_dir.mkdir(parents=True, exist_ok=True)
    dump(pipeline, save_dir / f"{name}_xgb.joblib")
    return pipeline


if __name__ == "__main__":
    train_base_XGBoost_Regressor("baseline")
