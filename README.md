## Project Overview
Short info: IMDb sentiment analysis using TF-IDF + LinearSVC.

## Dataset
- IMDb dataset from Hugging Face (`datasets` library)
- 25k train, 25k test, binary labels (0 = negative, 1 = positive)

## Preprocessing
- custom `clean_text` (regex, lowercase, stopwords, stemming)
- NLTK stopwords with "not" kept

## Features
- TF-IDF (max_features=10000, ngram_range=(1, 2))

## Model
- LinearSVC (sklearn)
- Training pipeline in `src/train_model.py`

## Evaluation
- Accuracy, precision, recall, F1-score
- Confusion matrix (see `notebooks/02_evaluation.ipynb`)

## How to Run
- `pip install -r requirements.txt`
- `python -m src.train_model`
- open `notebooks/02_evaluation.ipynb` for analysis
