import re
import nltk
from nltk.stem.porter import PorterStemmer
from nltk.corpus import stopwords

# Download stopwords once
nltk.download("stopwords", quiet=True)

ps = PorterStemmer()
all_stopwords = set(stopwords.words("english"))
all_stopwords.discard("not")  # keep "not" for sentiment


def clean_text(text: str) -> str:
    """
    Clean a single review:
    - keep only letters
    - lowercase
    - remove stopwords (except 'not')
    - apply stemming

    Args:
        text (str): Raw review text.

    Returns:
        str: Cleaned and preprocessed text.
    """
    text = re.sub("[^a-zA-Z]", " ", text)
    text = text.lower()
    words = text.split()
    words = [ps.stem(word) for word in words if word not in all_stopwords]
    cleaned_text = " ".join(words)
    return cleaned_text
