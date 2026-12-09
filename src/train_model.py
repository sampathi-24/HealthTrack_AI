
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


def train_model():

    # Project paths
    project_root = Path(__file__).resolve().parent.parent

    dataset_path = project_root / "data" / "symptoms_dataset.csv"
    models_path = project_root / "models"

    models_path.mkdir(parents=True, exist_ok=True)

    # Load dataset
    print("\nLoading dataset...")

    df = pd.read_csv(dataset_path)

    X = df["symptoms"]
    y = df["condition"]

    print("Dataset shape:", df.shape)
    print("Number of conditions:", y.nunique())

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    # Convert text into numerical features
    print("\nApplying TF-IDF vectorization...")

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2)
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    print("Training features:", X_train_tfidf.shape)
    print("Testing features:", X_test_tfidf.shape)

    # Train Logistic Regression model
    print("\nTraining Logistic Regression model...")

    model = LogisticRegression(
        max_iter=1000,
        random_state=42
    )

    model.fit(X_train_tfidf, y_train)

    # Evaluate model
    y_pred = model.predict(X_test_tfidf)

    accuracy = accuracy_score(y_test, y_pred)

    print("\n========== MODEL EVALUATION ==========")
    print(f"Accuracy: {accuracy * 100:.2f}%")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # Save model and vectorizer
    model_path = models_path / "symptom_model.pkl"
    vectorizer_path = models_path / "tfidf_vectorizer.pkl"

    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vectorizer_path)

    print("\n========== MODEL SAVED ==========")
    print("Model:", model_path)
    print("Vectorizer:", vectorizer_path)

    print("\nTraining completed successfully!")


if __name__ == "__main__":
    train_model()
