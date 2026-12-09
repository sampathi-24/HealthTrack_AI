
import joblib
from pathlib import Path


def predict_conditions(symptoms, top_n=3):

    # Locate saved model files
    project_root = Path(__file__).resolve().parent.parent

    model_path = project_root / "models" / "symptom_model.pkl"
    vectorizer_path = project_root / "models" / "tfidf_vectorizer.pkl"

    try:
        # Validate input
        if not symptoms or not symptoms.strip():
            raise ValueError("Please enter at least one symptom")

        # Load trained model and vectorizer
        model = joblib.load(model_path)
        vectorizer = joblib.load(vectorizer_path)

        # Convert input symptoms into numerical features
        symptoms_vector = vectorizer.transform([symptoms])

        # Get prediction scores for all conditions
        scores = model.predict_proba(symptoms_vector)[0]

        # Get top predicted conditions
        ranked_indices = scores.argsort()[::-1][:top_n]

        results = []

        for index in ranked_indices:
            results.append({
                "condition": model.classes_[index],
                "score": round(float(scores[index]) * 100, 2)
            })

        return results

    except ValueError:
        raise

    except Exception as error:
        print(f"Prediction error: {error}")
        raise RuntimeError(
            "Unable to predict conditions at this time"
        ) from error
