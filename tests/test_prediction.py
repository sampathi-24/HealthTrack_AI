
from src.predict import predict_conditions


def test_prediction_returns_top_three():

    symptoms = "fever chills body aches fatigue"

    results = predict_conditions(symptoms)

    assert len(results) == 3

    for result in results:
        assert "condition" in result
        assert "score" in result
        assert 0 <= result["score"] <= 100


def test_empty_symptoms():

    try:
        predict_conditions("")
        assert False, "Expected ValueError"

    except ValueError as error:
        assert str(error) == "Please enter at least one symptom"
