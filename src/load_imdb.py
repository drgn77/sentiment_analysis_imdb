from datasets import load_dataset
import pandas as pd


def load_imdb():
    """
    Load the IMDb sentiment analysis dataset from HuggingFace Datasets.

    Returns:
        train_df (pd.DataFrame): Training split with 'text' and 'label'.
        test_df (pd.DataFrame): Test split with 'text' and 'label'.
    """
    dataset = load_dataset("imdb")
    train_df = pd.DataFrame(dataset["train"])
    test_df = pd.DataFrame(dataset["test"])
    return train_df, test_df


if __name__ == "__main__":
    train_df, test_df = load_imdb()
    print(f"Train shape: {train_df.shape}")
    print(f"Test shape: {test_df.shape}")
    print(train_df.head())
