import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TASK_MODELS = {
    "regression": (
        "linear_regression",
        "random_forest",
        "xgboost",
    ),
    "classification": ("logistic_regression", "knn", "decision_tree"),
    "clustering": ("kmeans", "agglomerative", "dbscan"),
}


def _resolve_model(task, model):
    allowed = TASK_MODELS[task]
    if model is None:
        return allowed[0]
    if model not in allowed:
        raise SystemExit(
            f"Invalid --model {model!r} for task {task!r}. "
            f"Choose from: {', '.join(allowed)}"
        )
    return model


def run_compare(args):
    import compare_models

    sys.argv = [sys.argv[0]]
    if args.output_dir:
        sys.argv.extend(["--output-dir", str(args.output_dir)])
    if args.skip_knn:
        sys.argv.append("--skip-knn")
    if args.final_test:
        sys.argv.append("--final-test")
    return compare_models.main()


def run_test(args):
    from tests import run_all

    sys.argv = [sys.argv[0]]
    if args.fast:
        sys.argv.append("--fast")
    return run_all.main()


def run_train(args):
    model = _resolve_model(args.task, args.model)

    if args.task == "regression":
        if model == "linear_regression":
            from src.Regression.linear_regression import (
                train_base_Linear_Regression,
            )

            train_base_Linear_Regression(args.name, extended=args.extended)
        elif model == "random_forest":
            from src.Regression.random_forest_regressor import (
                train_base_Random_Forest_Regressor,
            )

            train_base_Random_Forest_Regressor(
                args.name, extended=args.extended
            )
        elif model == "xgboost":
            from src.Regression.xgboost_regressor import (
                train_base_XGBoost_Regressor,
            )

            train_base_XGBoost_Regressor(
                args.name, extended=args.extended
            )
    elif args.task == "classification":
        if model == "logistic_regression":
            from src.Classification.logistic_regression import (
                train_base_Logistic_Regression,
            )

            train_base_Logistic_Regression(args.name, extended=args.extended)
        elif model == "knn":
            from src.Classification.KNN import train_base_KNN

            train_base_KNN(args.name)
        elif model == "decision_tree":
            from src.Classification.decision_tree import (
                train_base_Decision_Tree,
            )

            train_base_Decision_Tree(args.name, extended=args.extended)
    elif args.task == "clustering":
        if model == "kmeans":
            from src.Clustering.Kmeans import train_base_KMeans

            train_base_KMeans(args.name)
        elif model == "agglomerative":
            from src.Clustering.agglomerative import (
                train_base_Agglomerative,
            )

            train_base_Agglomerative(args.name)
        elif model == "dbscan":
            from src.Clustering.dbscan import train_base_DBSCAN

            train_base_DBSCAN(args.name)


def run_predict(args):
    model = _resolve_model(args.task, args.model)

    if args.task == "regression":
        if model == "linear_regression":
            from src.Regression.general_regression_functions import (
                predict_with_regression,
            )

            predict_with_regression(
                args.name,
                args.data,
                "lr",
                ROOT / "artifacts",
                ROOT / "data",
            )
        elif model == "random_forest":
            from src.Regression.general_regression_functions import (
                predict_with_regression,
            )

            predict_with_regression(
                args.name,
                args.data,
                "rf",
                ROOT / "artifacts",
                ROOT / "data",
            )
        elif model == "xgboost":
            from src.Regression.general_regression_functions import (
                predict_with_regression,
            )

            predict_with_regression(
                args.name,
                args.data,
                "xgb",
                ROOT / "artifacts",
                ROOT / "data",
            )
    elif args.task == "classification":
        if model == "logistic_regression":
            from src.Classification.general_classification_functions import (
                predict_with_classification,
            )

            predict_with_classification(
                args.name,
                args.data,
                "logreg",
                ROOT / "artifacts",
                ROOT / "data",
            )
        elif model == "knn":
            from src.Classification.general_classification_functions import (
                predict_with_classification,
            )

            predict_with_classification(
                args.name,
                args.data,
                "knn",
                ROOT / "artifacts",
                ROOT / "data",
            )
        elif model == "decision_tree":
            from src.Classification.general_classification_functions import (
                predict_with_classification,
            )

            predict_with_classification(
                args.name,
                args.data,
                "dt",
                ROOT / "artifacts",
                ROOT / "data",
            )
    elif args.task == "clustering":
        if model == "kmeans":
            from src.Clustering.general_clustering_functions import (
                predict_with_clustering,
            )

            predict_with_clustering(
                args.name,
                args.data,
                "kmeans",
                ROOT / "artifacts",
                ROOT / "data",
            )
        else:
            raise SystemExit(
                f"{model} is transductive and does not support prediction"
            )


def main():
    parser = argparse.ArgumentParser(
        description="Hotel Booking Demand Machine Learning System"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    compare_parser = subparsers.add_parser(
        "compare", help="Run model comparison across all tasks"
    )
    compare_parser.add_argument("--output-dir", type=Path, default=None)
    compare_parser.add_argument("--skip-knn", action="store_true")
    compare_parser.add_argument("--final-test", action="store_true")
    compare_parser.set_defaults(func=run_compare)

    test_parser = subparsers.add_parser("test", help="Run project test suites")
    test_parser.add_argument("--fast", action="store_true")
    test_parser.set_defaults(func=run_test)

    train_parser = subparsers.add_parser("train", help="Train baseline models")
    train_parser.add_argument(
        "--task",
        choices=["regression", "classification", "clustering"],
        required=True,
    )
    train_parser.add_argument("--model", default=None)
    train_parser.add_argument("--name", default="baseline")
    train_parser.add_argument("--extended", action="store_true")
    train_parser.set_defaults(func=run_train)

    predict_parser = subparsers.add_parser(
        "predict", help="Generate predictions using saved artifacts"
    )
    predict_parser.add_argument(
        "--task",
        choices=["regression", "classification", "clustering"],
        required=True,
    )
    predict_parser.add_argument("--model", default=None)
    predict_parser.add_argument("--name", default="baseline")
    predict_parser.add_argument("--data", default="val")
    predict_parser.set_defaults(func=run_predict)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main() or 0)
