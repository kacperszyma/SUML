from app.predict import predict

VALID_SPECIES = {"Setosa", "Versicolor", "Virginica"}


def test_prediction_returns_valid_class():
    features = [5.1, 3.5, 1.4, 0.2]
    result = predict(features)
    assert result in VALID_SPECIES
