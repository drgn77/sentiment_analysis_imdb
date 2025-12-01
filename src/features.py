from src.prepare_data import prepare_data
from sklearn.feature_extraction.text import TfidfVectorizer


def build_features():
    """
    Convert cleaned training and test text into numerical TF-IDF feature vectors.

    Returns:
        X_train (sparse matrix): TF-IDF transformed training data.
        y_train (list[int]): Training labels.
        X_test (sparse matrix): TF-IDF transformed test data.
        y_test (list[int]): Test labels.
        tfidf_vectorizer (TfidfVectorizer): Fitted TF-IDF vectorizer.
    """
    X_train_text, y_train, X_test_text, y_test = prepare_data()

    tfidf_vectorizer = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
    )
    X_train = tfidf_vectorizer.fit_transform(X_train_text)
    X_test = tfidf_vectorizer.transform(X_test_text)

    return X_train, y_train, X_test, y_test, tfidf_vectorizer
