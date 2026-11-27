
import pandas as pd

from model_pipeline import train_model, evaluate_model


def test_train_model():
    x_train = pd.DataFrame({
        "Age": [20, 30, 40, 50, 60, 70],
        "Balance": [100, 200, 300, 400, 500, 600]
    })

    y_train = pd.Series([0, 0, 0, 1, 1, 1])

    model = train_model(x_train, y_train)

    assert model is not None
    assert hasattr(model, "predict")


def test_evaluate_model():
    x_train = pd.DataFrame({
        "Age": [20, 30, 40, 50, 60, 70],
        "Balance": [100, 200, 300, 400, 500, 600]
    })

    y_train = pd.Series([0, 0, 0, 1, 1, 1])

    model = train_model(x_train, y_train)

    accuracy = evaluate_model(model, x_train, y_train)

    assert 0 <= accuracy <= 1
