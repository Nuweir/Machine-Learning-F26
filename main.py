import argparse
import sys
from datetime import date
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


def run_dimensionality_reduction(args):
    from dimensionality_reduction_experiments import run_experiments

    return run_experiments()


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


def run_predictions_file(args):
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


def run_analyze(args):
    from src import app

    app.analyze()


def run_results(args):
    from src import app

    app.show_results()


def run_cluster(args):
    from src import app

    app.show_clusters(
        {"kmeans": "KMeans", "agglomerative": "Agglomerative", "dbscan": "DBSCAN"}[args.model]
    )


def run_predictions_single(args):
    from src import app

    details = {
        "LeadTime": args.lead_time,
        "StaysInWeekendNights": args.weekend_nights,
        "StaysInWeekNights": args.week_nights,
        "Adults": args.adults,
        "Children": args.children,
        "Babies": args.babies,
        "Country": args.country,
        "Meal": args.meal,
        "ReservedRoomType": args.room,
        "CustomerType": args.customer_type,
        "IsRepeatedGuest": int(args.repeated_guest),
        "PreviousCancellations": args.previous_cancellations,
        "PreviousBookingsNotCanceled": args.previous_stays,
    }
    if args.weekend_nights + args.week_nights < 1 or args.adults + args.children + args.babies < 1:
        raise SystemExit("A booking needs at least one night and one guest.")
    app.show_prediction(args.arrival, args.segment, args.adr, **details)


def run_tune(args):
    model = _resolve_model(args.task, args.model) if args.model else None

    if args.task == "classification":
        from src.tuning.classification import run_all

        # Amir's script tunes all three models and keeps the best one.
        run_all(skip_knn=args.skip_knn)
    elif args.task == "regression":
        if model in (None, "xgboost"):
            from src.Regression.optuna_xgboost_regressor_tuned import run
        elif model == "random_forest":
            from src.Regression.optuna_random_forest_regressor_tuned import run
        else:
            from src.Regression.linear_regression_tuned import run
        run()
    elif args.task == "clustering":
        from src.tuning.clustering import agglomerative, dbscan, kmeans

        if model in (None, "kmeans"):
            kmeans.main()
        elif model == "agglomerative":
            agglomerative.main(full=args.full)
        else:
            dbscan.main()


def _whole_number(text):
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be 0 or more")
    return value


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

    dimred_parser = subparsers.add_parser(
    "dimensionality-reduction",
    help="Run PCA and LDA dimensionality reduction experiments",
    )
    dimred_parser.set_defaults(func=run_dimensionality_reduction)
    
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

    file_parser = subparsers.add_parser(
        "predictions_file", help="Predict a whole CSV file or data split with a baseline model"
    )
    file_parser.add_argument(
        "--task",
        choices=["regression", "classification", "clustering"],
        required=True,
    )
    file_parser.add_argument("--model", default=None)
    file_parser.add_argument("--name", default="baseline")
    file_parser.add_argument("--data", default="val")
    file_parser.set_defaults(func=run_predictions_file)

    analyze_parser = subparsers.add_parser("analyze", help="Summarise the cleaned dataset")
    analyze_parser.set_defaults(func=run_analyze)

    results_parser = subparsers.add_parser(
        "results", help="Show saved baseline and tuned scores, without retraining"
    )
    results_parser.set_defaults(func=run_results)

    cluster_parser = subparsers.add_parser("cluster", help="Describe the tuned clusters")
    cluster_parser.add_argument("--model", choices=TASK_MODELS["clustering"], default="kmeans")
    cluster_parser.set_defaults(func=run_cluster)

    tune_parser = subparsers.add_parser("tune", help="Search for better hyperparameters")
    tune_parser.add_argument("--task", choices=list(TASK_MODELS), required=True)
    tune_parser.add_argument("--model", default=None)
    tune_parser.add_argument("--skip-knn", action="store_true")
    tune_parser.add_argument(
        "--full", action="store_true", help="agglomerative on every booking (~22 GB RAM)"
    )
    tune_parser.set_defaults(func=run_tune)

    single_parser = subparsers.add_parser(
        "predictions_single",
        help="Predict the price, cancellation and cluster of one booking",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    single_parser.add_argument("--arrival", type=date.fromisoformat, default="2017-07-15")
    single_parser.add_argument("--lead-time", type=_whole_number, default=51, help="days ahead")
    single_parser.add_argument("--weekend-nights", type=_whole_number, default=1)
    single_parser.add_argument("--week-nights", type=_whole_number, default=2)
    single_parser.add_argument("--adults", type=_whole_number, default=2)
    single_parser.add_argument("--children", type=_whole_number, default=0)
    single_parser.add_argument("--babies", type=_whole_number, default=0)
    single_parser.add_argument(
        "--segment",
        choices=["Online TA", "Offline TA/TO", "Direct", "Groups", "Corporate", "Complementary", "Aviation"],
        default="Online TA",
    )
    single_parser.add_argument(
        "--customer-type",
        choices=["Transient", "Transient-Party", "Contract", "Group"],
        default="Transient",
    )
    single_parser.add_argument("--country", default="PRT", help="three-letter code")
    single_parser.add_argument("--meal", choices=["BB", "HB", "FB", "SC"], default="BB")
    single_parser.add_argument("--room", choices=list("ABCDEFG"), default="A")
    single_parser.add_argument("--repeated-guest", action="store_true")
    single_parser.add_argument("--previous-cancellations", type=_whole_number, default=0)
    single_parser.add_argument("--previous-stays", type=_whole_number, default=0)
    single_parser.add_argument("--adr", type=float, default=None, help="price, if already known")
    single_parser.set_defaults(func=run_predictions_single)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    main()
