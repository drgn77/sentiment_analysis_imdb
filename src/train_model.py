from src.features import build_features
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
import joblib
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)


def train_model():
    """
    Train a LinearSVC classifier on TF-IDF features generated from IMDb reviews.

    Saves:
        - models/linear_svc_imdb.pkl  (trained classifier)
        - models/imdb_tfidf.pkl       (fitted TF-IDF vectorizer)
        - data/X_test.pkl, data/y_test.pkl (test data for evaluation notebook)

    Returns:
        classifier (LinearSVC): Trained classifier.
        tfidf_vectorizer (TfidfVectorizer): Fitted TF-IDF vectorizer.
        y_pred (np.ndarray): Predictions on the test set.
        y_test (list[int]): True labels for the test set.
    """
    print("Training model...")

    X_train, y_train, X_test, y_test, tfidf_vectorizer = build_features()

    classifier = LinearSVC(random_state=42)
    classifier.fit(X_train, y_train)

    y_pred = classifier.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    print("=== Model Evaluation ===")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")

    joblib.dump(classifier, os.path.join(MODEL_DIR, "linear_svc_imdb.pkl"))
    joblib.dump(tfidf_vectorizer, os.path.join(MODEL_DIR, "imdb_tfidf.pkl"))
    joblib.dump(X_test, os.path.join(DATA_DIR, "X_test.pkl"))
    joblib.dump(y_test, os.path.join(DATA_DIR, "y_test.pkl"))

    return classifier, tfidf_vectorizer, y_pred, y_test


if __name__ == "__main__":
    train_model()
