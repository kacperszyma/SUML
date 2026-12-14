"""Prediction logic for the Iris app.

This module loads the classifier that train_model.py selected and saved as
app/model.joblib, plus app/model_meta.json, which tells which MLflow run
produced that model. It does not train anything: the fitted state (and the
feature scaler, if the model uses one) is already inside model.joblib.
"""

import hashlib
import io
import json
from pathlib import Path

import joblib
from sklearn.datasets import load_iris

# Find the files relative to THIS file, not to the folder the user runs the
# command from. Both files are in app/, next to this module.
APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "model.joblib"
META_PATH = APP_DIR / "model_meta.json"

# Load the model once, when the module is first imported. Read the bytes
# first, so the fingerprint below is of exactly the model that is in memory.
_model_bytes = MODEL_PATH.read_bytes()
model = joblib.load(io.BytesIO(_model_bytes))
MODEL_SHA256 = hashlib.sha256(_model_bytes).hexdigest()

# Metadata written by train_model.py at the same time as model.joblib.
# None if the file does not exist (for example, an old model without it).
MODEL_META = (
    json.loads(META_PATH.read_text(encoding="utf-8")) if META_PATH.exists() else None
)

# True only if model_meta.json describes the model file that was loaded.
META_MATCHES_MODEL = MODEL_META is not None and MODEL_META.get("model_sha256") == MODEL_SHA256

# The model returns numeric labels 0, 1, 2.
# The Iris dataset gives the name for each label in the same order:
# 0 -> setosa, 1 -> versicolor, 2 -> virginica.
SPECIES_NAMES = load_iris().target_names

# Training order of the features (iris.feature_names in train_model.py).
FEATURE_ORDER = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]


def predict(features):
    """Predict the Iris species for one flower.

    features: four numbers in training order:
        [sepal length, sepal width, petal length, petal width], in cm.
    Returns the species name, for example "Setosa".
    """
    if len(features) != len(FEATURE_ORDER):
        raise ValueError(
            f"Expected {len(FEATURE_ORDER)} features in this order: "
            f"{FEATURE_ORDER}. Got {len(features)}."
        )

    # Outer list = a collection of samples, inner list = one flower.
    # scikit-learn's predict() always expects a 2D input.
    sample = [[float(value) for value in features]]

    label = model.predict(sample)[0]  # numeric label, e.g. 0
    return str(SPECIES_NAMES[label]).capitalize()


if __name__ == "__main__":
    # Quick check without Streamlit: python app/predict.py
    if MODEL_META:
        print(f"Model: {MODEL_META['best_model']} (run {MODEL_META['mlflow_run_id']})")
    print(predict([5.1, 3.5, 1.4, 0.2]))  # expected: Setosa
    print(predict([7.0, 3.2, 4.7, 1.4]))  # expected: Versicolor
    print(predict([6.3, 3.3, 6.0, 2.5]))  # expected: Virginica
