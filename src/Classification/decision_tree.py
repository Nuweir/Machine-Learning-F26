import sys
from pathlib import Path

from joblib import dump
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model_data import (  # noqa: E402
    build_model_pipeline,
    fit_model,
    prepare_splits,
)
from src.Classification.general_classification_functions import (  # noqa: E402
    show_validation_results,
)
from src.preprocessing.pipeline import JUDGMENT_COLUMNS  # noqa: E402

current_dir = Path(__file__).resolve().parent
artifact_dir = current_dir.resolve().parents[1] / "artifacts"


def train_base_Decision_Tree(
    name, duplicate_weight=0.0, extended=False, output_dir=None
):
    include_judgment = (
        tuple(JUDGMENT_COLUMNS["classification"]) if extended else ()
    )
    return _train_decision_tree(
        name,
        DecisionTreeClassifier(random_state=42),
        duplicate_weight,
        include_judgment,
        output_dir,
    )


def train_parameterized_Decision_Tree(
    name,
    criterion="gini",
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    class_weight=None,
    random_state=42,
    duplicate_weight=0.0,
    extended=False,
    output_dir=None,
):
    include_judgment = (
        tuple(JUDGMENT_COLUMNS["classification"]) if extended else ()
    )
    clf = DecisionTreeClassifier(
        criterion=criterion,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        random_state=random_state,
    )
    return _train_decision_tree(
        name, clf, duplicate_weight, include_judgment, output_dir
    )


def _train_decision_tree(
    name, clf, duplicate_weight, include_judgment=(), output_dir=None
):
    train, val, _ = prepare_splits("classification", duplicate_weight)
    X_train, y_train, w_train = train
    X_val, y_val, _ = val

    pipeline = build_model_pipeline(
        "classification",
        clf,
        include_judgment=include_judgment,
    )
    fit_model(
        pipeline,
        X_train,
        y_train,
        w_train if duplicate_weight else None,
    )

    y_pred = pipeline.predict(X_val)
    y_prob = pipeline.predict_proba(X_val)[:, 1]
    show_validation_results(
        pipeline,
        y_val,
        y_pred,
        y_prob,
        X_train,
        y_train,
        cv=5,
        report_label="DecisionTreeClassifier",
        cv_splitter=StratifiedKFold(
            n_splits=5, shuffle=True, random_state=42
        ),
        include_pr_auc=True,
    )

    save_dir = Path(output_dir) if output_dir is not None else artifact_dir
    save_dir.mkdir(parents=True, exist_ok=True)
    dump(pipeline, save_dir / f"{name}_dt.joblib")
    return pipeline


if __name__ == "__main__":
    train_base_Decision_Tree("baseline")
