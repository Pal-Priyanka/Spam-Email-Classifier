# Spam Email Classifier

## Overview
An NLP-based machine learning project that classifies emails as spam or not spam
using TF-IDF vectorization and Naive Bayes classification, with Logistic Regression
as a comparison model — built with Python, NLTK, Scikit-learn, and Seaborn.

## Technologies Used
- Python 3.x
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Matplotlib
- Seaborn
- WordCloud

## Features
- Full text preprocessing: lowercasing, stopword removal, stemming
- TF-IDF vectorization with unigrams and bigrams (max 5000 features)
- Dual model training: Multinomial Naive Bayes vs Logistic Regression
- Evaluation: Accuracy, Precision, Recall, F1-Score, Confusion Matrix
- Word clouds for spam and ham email vocabulary
- Live prediction demo with confidence scores

## How to Run
1. Clone the repo
2. Install requirements: `pip install -r requirements.txt`
3. Run: `python main.py`

## Results
- Accuracy and F1-Score metrics are printed to the console upon execution.
- Detailed performance comparisons between Naive Bayes and Logistic Regression are provided.
- All visualization screenshots are available in the `/screenshots` folder.

## Future Improvements
- Deploy as a real-time email filter using Flask or FastAPI
- Experiment with transformer models (BERT, DistilBERT)
- Add support for HTML email parsing
- Tune hyperparameters using GridSearchCV
