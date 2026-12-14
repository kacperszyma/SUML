"""Streamlit interface for the Iris predictor.

Run from the project root:
    streamlit run app/app.py
"""

import streamlit as st

from predict import META_MATCHES_MODEL, MODEL_META, predict

# Local MLflow UI. The link works when `mlflow server ... --port 5000` runs on
# the same computer as the browser.
MLFLOW_UI_URL = "http://localhost:5000"

st.title("Iris Species Predictor")
st.write(
    "This app predicts the species of an iris flower "
    "(Setosa, Versicolor or Virginica) from four measurements. "
    "Enter the values in **centimeters**, then click **Predict**."
)

# One numeric input per feature, in the training order.
# Defaults are a typical Setosa flower.
sepal_length = st.number_input(
    "Sepal length (cm)", min_value=0.0, max_value=10.0, value=5.1, step=0.1
)
sepal_width = st.number_input(
    "Sepal width (cm)", min_value=0.0, max_value=10.0, value=3.5, step=0.1
)
petal_length = st.number_input(
    "Petal length (cm)", min_value=0.0, max_value=10.0, value=1.4, step=0.1
)
petal_width = st.number_input(
    "Petal width (cm)", min_value=0.0, max_value=10.0, value=0.2, step=0.1
)

if st.button("Predict", type="primary"):
    # Same order as in training: sepal length, sepal width, petal length, petal width.
    features = [sepal_length, sepal_width, petal_length, petal_width]
    species = predict(features)
    st.success(f"Predicted species: **{species}**")

# Footer: a summary of app/model_meta.json. It reads the saved metadata only;
# it does not train or query MLflow.
st.divider()
if MODEL_META is None:
    st.warning("app/model_meta.json not found. Run `python train_model.py` to create it.")
else:
    if not META_MATCHES_MODEL:
        st.warning(
            "app/model.joblib and app/model_meta.json do not belong to the same "
            "training run. Run `python train_model.py` again, then restart the app."
        )
    run_id = MODEL_META["mlflow_run_id"]
    run_url = f"{MLFLOW_UI_URL}/#/experiments/{MODEL_META['mlflow_experiment_id']}/runs/{run_id}"
    registered = MODEL_META["registered_model"]
    metrics = MODEL_META["metrics"]
    split = MODEL_META["metrics_split"]
    st.markdown(
        "  \n".join(
            [
                f"**Version:** {MODEL_META['version']}",
                f"**Best model:** {MODEL_META['best_model']}",
                f"**MLflow run:** [`{run_id}`]({run_url})",
                f"**Accuracy ({split}):** {metrics['accuracy']:.3f}",
                f"**F1-macro ({split}):** {metrics['f1_macro']:.3f}",
                f"**Registry:** {registered['name']} version {registered['version']}",
                f"[Open MLflow UI]({MLFLOW_UI_URL})",
            ]
        )
    )
