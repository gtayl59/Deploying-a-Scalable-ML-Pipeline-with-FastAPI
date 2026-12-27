import pytest
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from ml.data import process_data
from ml.model import compute_model_metrics, inference, train_model

PROJECT_PATH = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = data_path = os.path.join(PROJECT_PATH, "data", "census.csv")

CAT_FEATURES = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]


def test_train_model():
    """
    check that we get back our expected types and data from our train_model method
    """
    data = pd.read_csv(DATA_PATH).head(1000)
    X_train, y_train, encoder, lb = process_data(
        data,
        categorical_features=CAT_FEATURES,
        label="salary",
        training=True    
    )

    # use the train_model function to train the model on the test dataset
    model = train_model(X_train, y_train)

    # use the inference functiom to run the model inferences on the test dataset.
    preds = inference(model, X_train)

    # ensure our model is a RandomForestClassifier
    assert isinstance(model, RandomForestClassifier)
    # ensure our preds inference returned an array
    assert isinstance(preds, np.ndarray)
    # ensure there is one prediction for each row of the input data
    assert len(preds) == len(X_train)
    # ensure every prediction is either 0 or 1
    assert set(preds) <= {0, 1}


def test_compute_model_metrics():
    """
    check that computer_model_metrics returns the correct values when hard coded values are supplied
    we're mostly checking that the parameters are being submitted and returned in the correct order 
    """
    # truth is the actual - preds is the prediction
    truth = np.array([1, 1, 1, 1, 0, 0])
    preds = np.array([1, 1, 0, 0, 1, 0])  # 2 true positives, 2 false negatives, 1 false positive, 1 true negative

    precision, recall, fbeta = compute_model_metrics(truth, preds)

    # 2 true positives, 1 false positive, 2 false negatives
    assert precision == pytest.approx(2 / 3)    # true positives / all positive predictions
    assert recall == pytest.approx(2 / 4)       # true positives / all actual positive
    assert fbeta == pytest.approx(4 / 7)        # 2*TP / (2*TP + FP + FN) = 4 / (4 + 1 + 2)


def test_train_split_size():
    """
    check that the 80/20 split has the expected sizes, and the processed training and testing data have the same structure
    """
    data = pd.read_csv(DATA_PATH)
    train, test = train_test_split(
        data,
        test_size=0.20,
        random_state=42,
        stratify=data["salary"]
    )

    X_train, y_train, encoder, lb = process_data(
        train,
        categorical_features=CAT_FEATURES,
        label="salary",
        training=True    
    )

    X_test, y_test, _, _ = process_data(
        test,
        categorical_features=CAT_FEATURES,
        label="salary",
        training=False,
        encoder=encoder,
        lb=lb
    )

    assert len(X_train) + len(X_test) == len(data)
    assert len(X_test) == pytest.approx(len(data) * 0.20, abs=1)
    assert X_train.shape[1] == X_test.shape[1]