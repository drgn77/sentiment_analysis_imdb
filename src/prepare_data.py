from src.load_imdb import load_imdb
from src.data_preprocessing import clean_text


def prepare_data():
    """
    Prepare cleaned training and test text data for feature extraction.

    Workflow:
    - Load IMDb dataset
    - Clean all reviews using clean_text()
    - Keep text and labels separate

    Returns:
        X_train_text (list[str]): Cleaned training reviews.
        y_train (list[int]): Training labels.
        X_test_text (list[str]): Cleaned test reviews.
        y_test (list[int]): Test labels.
    """
    train_df, test_df = load_imdb()

    X_train_text = [clean_text(review) for review in train_df["text"]]
    X_test_text = [clean_text(review) for review in test_df["text"]]

    y_train = train_df["label"].tolist()
    y_test = test_df["label"].tolist()

    return X_train_text, y_train, X_test_text, y_test


if __name__ == "__main__":
    X_train_text, y_train, X_test_text, y_test = prepare_data()
    print(f"Samples (train): {len(X_train_text)}")
    print(f"Samples (test): {len(X_test_text)}")
