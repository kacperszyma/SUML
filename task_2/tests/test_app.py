from app.predict import META_MATCHES_MODEL, MODEL_META, predict

VALID_SPECIES = {"Setosa", "Versicolor", "Virginica"}


def test_prediction_returns_valid_class():
    features = [5.1, 3.5, 1.4, 0.2]
    result = predict(features)
    assert result in VALID_SPECIES


def test_model_meta_has_required_fields():
    assert MODEL_META is not None, "app/model_meta.json is missing"
    for key in ("best_model", "metrics", "mlflow_run_id", "version"):
        assert key in MODEL_META
    assert {"accuracy", "f1_macro"} <= MODEL_META["metrics"].keys()


def test_model_file_matches_meta():
    # Fails if app/model.joblib was replaced without the model_meta.json
    # of the same training run (or the other way round).
    assert META_MATCHES_MODEL
