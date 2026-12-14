# SUML

## Iris Streamlit app (Docker)

Run these commands from the `task_2` folder, which contains the `Dockerfile`.

Build the image:

```bash
docker build -t iris-streamlit .
```

Start the container:

```bash
docker run -p 8501:8501 iris-streamlit
```

Open http://localhost:8501

## Experiment tracking with MLflow

Run all commands from the `task_2` folder.

Install the training dependencies (the app dependencies plus a pinned MLflow):

```bash
pip install -r requirements-train.txt
```

Terminal 1: start the MLflow server and keep it running. It stores runs and the
Model Registry in `mlflow.db` and artifacts in `mlartifacts/` (both are git-ignored).

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000
```

Terminal 2: train and compare the four models.

```bash
python train_model.py
```

One execution:

- splits Iris 60 / 20 / 20 into train / validation / test (`random_state=42`, stratified);
- logs one run per model (Random Forest, Logistic Regression, SVM, KNN) in the
  `iris-model-zoo` experiment, with parameters, tags, validation metrics
  (`val_*`), a confusion matrix, a classification report, a `.joblib` file and an MLflow model;
- selects the model with the highest validation F1-macro. If models tie, the
  5-fold cross-validation F1-macro on the training split (`cv_f1_macro`) decides;
- scores only the winner on the test split (`test_*` metrics);
- registers only the winner as a new version of `IrisModel`;
- writes `app/model.joblib` and `app/model_meta.json` for the same winning run.

Open http://localhost:5000 to see the runs and the registered model. Then start the app:

```bash
streamlit run app/app.py
```

The app footer shows the project version, the best model, its MLflow run ID,
the validation accuracy, the registry version and a link to the MLflow UI.
After you train again, restart the app so that it loads the new model.
