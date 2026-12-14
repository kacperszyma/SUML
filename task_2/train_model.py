"""Train four Iris classifiers, track them with MLflow and ship the best one.

One execution of this script:
  1. splits Iris into train / validation / test sets (fixed random_state),
  2. trains Random Forest, Logistic Regression, SVM and KNN on the TRAIN set,
  3. logs one MLflow run per model: parameters, tags, VALIDATION metrics
     and artifacts (confusion matrix, classification report, .joblib model,
     MLflow model),
  4. selects the model with the highest validation F1-macro (a tie is
     broken by cross-validation F1-macro on the training split),
  5. scores only that model on the TEST set, as a final check,
  6. registers only that model as a new version of "IrisModel",
  7. saves it as app/model.joblib and writes app/model_meta.json,
  8. loads app/model.joblib again and checks that it predicts correctly.

Start the MLflow server first, from this folder, and keep it running:
    mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000
Then, in a second terminal:
    python train_model.py
"""

import hashlib
import json
import math
import os
import sys
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from matplotlib.figure import Figure
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_VERSION = "v1.0.0"  # Our own project label. NOT the registry version.
EXPERIMENT_NAME = "iris-model-zoo"
REGISTERED_MODEL_NAME = "IrisModel"
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
RANDOM_STATE = 42
CV_FOLDS = 5  # Folds for the tie-break score. The same folds for every model.

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "app" / "model.joblib"
META_PATH = PROJECT_DIR / "app" / "model_meta.json"

# The four candidates. "params" is used to build the classifier AND is logged
# to MLflow, so the run shows exactly the settings that were trained.
# Scaling changes distances and regularisation for LR, SVM and KNN, so those
# get a StandardScaler inside a Pipeline. Trees split on thresholds, so the
# Random Forest does not need it.
# MLflow saves sklearn models with skops, which loads only types it trusts.
# "skops_trusted_types" lists the extra types each model holds; we trained
# these objects ourselves in this script, so it is safe to trust them.
MODELS = [
    {
        "name": "Random Forest",
        "estimator": RandomForestClassifier,
        "params": {"n_estimators": 100, "max_depth": None, "random_state": RANDOM_STATE},
        "scale": False,
        "skops_trusted_types": ["sklearn.tree._tree.Tree"],
    },
    {
        "name": "Logistic Regression",
        "estimator": LogisticRegression,
        "params": {"C": 1.0, "solver": "lbfgs", "max_iter": 1000},
        "scale": True,
    },
    {
        # Plain SVC has no predict_proba (scikit-learn 1.9 deprecated
        # SVC(probability=True)), so its ROC-AUC is recorded as
        # "not calculated" instead of an invented number.
        "name": "SVM",
        "estimator": SVC,
        "params": {"C": 1.0, "kernel": "rbf", "gamma": "scale"},
        "scale": True,
    },
    {
        # Same k as the Delivery 1 model, now with scaled features.
        "name": "KNN",
        "estimator": KNeighborsClassifier,
        "params": {"n_neighbors": 3, "weights": "uniform"},
        "scale": True,
        "skops_trusted_types": [
            "sklearn.neighbors._kd_tree.KDTree",
            "sklearn.metrics._dist_metrics.EuclideanDistance64",
        ],
    },
]

START_SERVER_HINT = (
    "Start it first, from this folder, and keep it running:\n"
    "    mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000"
)


def check_tracking_server(uri):
    """Stop at once with a clear message if the MLflow server is not running.

    Without this check, the MLflow client retries for a long time before it fails.
    """
    if not uri.startswith(("http://", "https://")):
        return
    try:
        with urllib.request.urlopen(f"{uri.rstrip('/')}/health", timeout=5):
            pass
    except OSError as error:
        sys.exit(f"Cannot reach the MLflow server at {uri} ({error}).\n{START_SERVER_HINT}")


def split_data():
    """Return one reproducible train / validation / test split (60 / 20 / 20).

    The test part is the same 20 % as in Delivery 1 (same test_size,
    random_state and stratify). The other 80 % is split again into train and
    validation. stratify keeps the three species balanced in every part.
    """
    iris = load_iris()
    X_rest, X_test, y_rest, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=RANDOM_STATE, stratify=iris.target
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=0.25, random_state=RANDOM_STATE, stratify=y_rest
    )
    return {
        "train": (X_train, y_train),
        "val": (X_val, y_val),
        "test": (X_test, y_test),
        "class_names": list(iris.target_names),
    }


def build_model(spec):
    classifier = spec["estimator"](**spec["params"])
    if spec["scale"]:
        # The scaler is fitted inside the pipeline on training data only, and
        # it is saved with the model, so the app scales its input the same way.
        return Pipeline([("scaler", StandardScaler()), ("classifier", classifier)])
    return classifier


def compute_metrics(model, X, y):
    """Return (metrics, predictions). A metric that cannot be calculated is None."""
    y_pred = model.predict(X)
    metrics = {
        "accuracy": accuracy_score(y, y_pred),
        "f1_macro": f1_score(y, y_pred, average="macro"),
        "precision_macro": precision_score(y, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y, y_pred, average="macro", zero_division=0),
        "roc_auc_ovr_macro": None,
    }
    # Multiclass ROC-AUC needs one probability per class, not only the labels.
    if hasattr(model, "predict_proba"):
        metrics["roc_auc_ovr_macro"] = roc_auc_score(
            y, model.predict_proba(X), multi_class="ovr", average="macro"
        )
    return metrics, y_pred


def write_confusion_matrix(path, y_true, y_pred, class_names, title):
    # A plain Figure (not pyplot) writes the PNG without opening a window.
    fig = Figure(figsize=(5, 4), layout="tight")
    ax = fig.subplots()
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=class_names, ax=ax, colorbar=False
    )
    ax.set_title(title)
    fig.savefig(path, dpi=120)


def train_and_log(spec, data, batch_id):
    """Train one model inside its own MLflow run and log everything about it."""
    X_train, y_train = data["train"]
    X_val, y_val = data["val"]
    class_names = data["class_names"]
    model = build_model(spec)

    with mlflow.start_run(run_name=spec["name"]) as run:
        mlflow.set_tags(
            {
                "version": PROJECT_VERSION,
                "model_name": spec["name"],
                "dataset": "iris",
                "metrics_split": "validation",
                "batch_id": batch_id,  # The four runs of one execution share this.
            }
        )
        mlflow.log_params(spec["params"])
        mlflow.log_param("feature_scaling", "StandardScaler" if spec["scale"] else "none")
        mlflow.log_params(
            {"n_train_samples": len(y_train), "n_val_samples": len(y_val), "cv_folds": CV_FOLDS}
        )

        # Tie-break score: cross-validation on the TRAINING split only.
        # cross_val_score fits copies of the model; "model" itself stays unfitted here.
        folds = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        cv_scores = cross_val_score(model, X_train, y_train, cv=folds, scoring="f1_macro")
        mlflow.log_metrics(
            {"cv_f1_macro": cv_scores.mean(), "cv_f1_macro_std": cv_scores.std()}
        )

        model.fit(X_train, y_train)  # Validation and test data never go into fit().
        metrics, y_pred = compute_metrics(model, X_val, y_val)

        # "val_" in the name says which split produced the number.
        for key, value in metrics.items():
            if value is not None:
                mlflow.log_metric(f"val_{key}", value)
        if metrics["roc_auc_ovr_macro"] is None:
            final_step = model[-1] if isinstance(model, Pipeline) else model
            mlflow.set_tag(
                "roc_auc_status",
                f"not calculated: {type(final_step).__name__} has no predict_proba",
            )
        else:
            mlflow.set_tag("roc_auc_status", "calculated: predict_proba, one-vs-rest, macro")

        # One temporary folder per run, so files of different models never overwrite each other.
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            write_confusion_matrix(
                tmp / "confusion_matrix.png",
                y_val,
                y_pred,
                class_names,
                f"{spec['name']} - validation set",
            )
            report = classification_report(
                y_val, y_pred, target_names=class_names, digits=3, zero_division=0
            )
            (tmp / "classification_report.txt").write_text(
                f"Model: {spec['name']}\nSplit: validation ({len(y_val)} samples)\n\n{report}",
                encoding="utf-8",
            )
            joblib.dump(model, tmp / "model.joblib")
            for name in ("confusion_matrix.png", "classification_report.txt", "model.joblib"):
                mlflow.log_artifact(str(tmp / name))

        # MLflow's own model format. This is what the Model Registry can register.
        model_info = mlflow.sklearn.log_model(
            model,
            name="model",
            signature=infer_signature(X_train, model.predict(X_train)),
            input_example=X_train[:3],
            skops_trusted_types=spec.get("skops_trusted_types"),
        )

    print(
        f"  {spec['name']:<20} val F1-macro={metrics['f1_macro']:.4f}  "
        f"accuracy={metrics['accuracy']:.4f}  cv F1-macro={cv_scores.mean():.4f}  "
        f"run_id={run.info.run_id}"
    )
    return {
        "name": spec["name"],
        "model": model,
        "metrics": metrics,
        "cv_f1_macro": cv_scores.mean(),
        "run_id": run.info.run_id,
        "experiment_id": run.info.experiment_id,
        "model_uri": model_info.model_uri,  # Where MLflow stored this run's model.
    }


def select_winner(results):
    """The highest validation F1-macro wins.

    Iris is small: with 30 validation flowers, the models often make the same
    mistakes and tie. Then the tied model with the highest cross-validation
    F1-macro on the training split wins. If that also ties, the model listed
    first in MODELS wins.
    """
    best_f1 = max(r["metrics"]["f1_macro"] for r in results)
    tied = [r for r in results if math.isclose(r["metrics"]["f1_macro"], best_f1, abs_tol=1e-12)]
    winner = max(tied, key=lambda r: r["cv_f1_macro"])  # max() keeps the first on a tie.
    if len(tied) > 1:
        names = ", ".join(r["name"] for r in tied)
        print(f"\nTie on validation F1-macro ({best_f1:.4f}): {names}.")
        print(
            f"Tie-break by training-split CV F1-macro -> {winner['name']} "
            f"({winner['cv_f1_macro']:.4f})."
        )
    return winner


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rounded(metrics):
    return {k: (None if v is None else round(v, 4)) for k, v in metrics.items()}


def save_for_app(winner, test_metrics, registry_version):
    """Write app/model.joblib and app/model_meta.json for the same winning run."""
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(winner["model"], MODEL_PATH)
    meta = {
        "best_model": winner["name"],
        "version": PROJECT_VERSION,
        "mlflow_run_id": winner["run_id"],
        "mlflow_experiment": EXPERIMENT_NAME,
        "mlflow_experiment_id": winner["experiment_id"],
        "selection_metric": "f1_macro",
        "tie_break_metric": "cv_f1_macro",
        "metrics_split": "validation",
        "metrics": rounded(winner["metrics"]),
        "cv_f1_macro": round(winner["cv_f1_macro"], 4),
        "test_metrics": rounded(test_metrics),
        "registered_model": {"name": REGISTERED_MODEL_NAME, "version": registry_version},
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        # Fingerprint of app/model.joblib. The app and the tests use it to
        # check that the model file and this metadata belong together.
        "model_sha256": file_sha256(MODEL_PATH),
    }
    META_PATH.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def verify_saved_model(winner, X_val, y_val):
    """Load app/model.joblib from disk and check it is the winning model."""
    loaded = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))

    if meta["mlflow_run_id"] != winner["run_id"]:
        raise RuntimeError("model_meta.json does not name the winning run.")
    if meta["model_sha256"] != file_sha256(MODEL_PATH):
        raise RuntimeError("model.joblib changed after model_meta.json was written.")
    if not (loaded.predict(X_val) == winner["model"].predict(X_val)).all():
        raise RuntimeError("The saved model predicts differently from the winning model.")

    species = load_iris().target_names[loaded.predict([[5.1, 3.5, 1.4, 0.2]])[0]]
    print(f"Check: loaded app/model.joblib predicts '{species}' for [5.1, 3.5, 1.4, 0.2].")


def main():
    check_tracking_server(TRACKING_URI)
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    data = split_data()
    X_val, y_val = data["val"]
    X_test, y_test = data["test"]
    batch_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    print(
        f"Split: {len(data['train'][1])} train / {len(y_val)} validation / {len(y_test)} test. "
        f"Models are compared on the validation split."
    )

    print(f"\nTraining {len(MODELS)} models (experiment '{EXPERIMENT_NAME}', batch {batch_id}):")
    results = [train_and_log(spec, data, batch_id) for spec in MODELS]

    winner = select_winner(results)

    client = MlflowClient()
    for result in results:
        client.set_tag(result["run_id"], "selected", str(result is winner).lower())

    # The test set is used once, for the chosen model only, after the choice.
    test_metrics, _ = compute_metrics(winner["model"], X_test, y_test)
    for key, value in test_metrics.items():
        if value is not None:
            client.log_metric(winner["run_id"], f"test_{key}", value)

    # Register only the winner. If IrisModel exists, MLflow adds a new version.
    model_version = mlflow.register_model(
        winner["model_uri"],
        REGISTERED_MODEL_NAME,
        # "project_version", not "version": the registry numbers its own versions.
        tags={"project_version": PROJECT_VERSION, "best_model": winner["name"]},
    )
    registry_version = int(model_version.version)

    save_for_app(winner, test_metrics, registry_version)
    verify_saved_model(winner, X_val, y_val)

    print("\nRanking (validation F1-macro decides, training-split CV F1-macro breaks ties):")
    ranking = sorted(
        results, key=lambda r: (r["metrics"]["f1_macro"], r["cv_f1_macro"]), reverse=True
    )
    for r in ranking:
        auc = r["metrics"]["roc_auc_ovr_macro"]
        auc_text = "not calculated" if auc is None else f"{auc:.4f}"
        print(
            f"  {r['name']:<20} val_f1_macro={r['metrics']['f1_macro']:.4f}  "
            f"cv_f1_macro={r['cv_f1_macro']:.4f}  "
            f"val_accuracy={r['metrics']['accuracy']:.4f}  val_roc_auc={auc_text}"
        )
    print(
        f"\nTest set (final check of the winner only): "
        f"accuracy={test_metrics['accuracy']:.4f}  f1_macro={test_metrics['f1_macro']:.4f}"
    )
    print(
        f"Registered: {REGISTERED_MODEL_NAME} version {registry_version} "
        f"(run {winner['run_id']})"
    )
    print(f"Saved: {MODEL_PATH.relative_to(PROJECT_DIR)} and {META_PATH.relative_to(PROJECT_DIR)}")
    print(
        f"\nBEST MODEL: {winner['name']} "
        f"(validation F1-macro = {winner['metrics']['f1_macro']:.4f})"
    )


if __name__ == "__main__":
    main()
