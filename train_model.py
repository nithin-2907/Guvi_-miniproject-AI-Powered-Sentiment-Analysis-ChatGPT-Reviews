"""
Train sentiment classification models.
Saves models & metrics under ./models/

Usage:
    python train_model.py --data ./data/chatgpt_reviews_clean.csv
"""

import argparse
import json
import os

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

DATA_DEFAULT = r'D:\Guvi-miniproject-AI-Powered-Sentiment-Analysis-ChatGPT-Reviews-main\chatgpt_reviews_clean.csv'
MODELS_DIR = r'D:\Guvi-miniproject-AI-Powered-Sentiment-Analysis-ChatGPT-Reviews-main'


def train(data_path, models_dir=MODELS_DIR):
    os.makedirs(models_dir, exist_ok=True)
    df = pd.read_csv(data_path)

    df = df[df['language'].isin(['en', 'unknown', '']) | df['language'].isna()]
    X = df['clean_review'].fillna('')
    y = df['sentiment']

    if y.nunique() < 2:
        raise ValueError('Need at least 2 sentiment classes to train.')

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, test_size=0.2, random_state=42)

    # Logistic Regression model
    pipe = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=20000, ngram_range=(1, 2))),
        ('clf', LogisticRegression(max_iter=2000, random_state=42))
    ])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    metrics = {
        'accuracy': float(accuracy_score(y_test, preds)),
        'report': classification_report(y_test, preds, output_dict=True),
        'confusion_matrix': confusion_matrix(y_test, preds).tolist()
    }

    lr_path = os.path.join(models_dir, 'tfidf_logreg.joblib')
    joblib.dump(pipe, lr_path)
    print('✅ Saved LogisticRegression model to', lr_path)

    # Naive Bayes model
    nb_pipe = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=20000, ngram_range=(1, 2))),
        ('clf', MultinomialNB())
    ])
    nb_pipe.fit(X_train, y_train)
    nb_preds = nb_pipe.predict(X_test)

    nb_metrics = {
        'accuracy': float(accuracy_score(y_test, nb_preds)),
        'report': classification_report(y_test, nb_preds, output_dict=True),
        'confusion_matrix': confusion_matrix(y_test, nb_preds).tolist()
    }

    nb_path = os.path.join(models_dir, 'tfidf_nb.joblib')
    joblib.dump(nb_pipe, nb_path)
    print('✅ Saved Naive Bayes model to', nb_path)

    metrics_all = {'logreg': metrics, 'naive_bayes': nb_metrics}
    metrics_path = os.path.join(models_dir, 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics_all, f, indent=2)
    print('📊 Metrics saved to', metrics_path)

    return lr_path, nb_path, metrics_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', '-d', default=DATA_DEFAULT, help='Cleaned data CSV')
    parser.add_argument('--models_dir', '-m', default=MODELS_DIR, help='Output directory')
    args = parser.parse_args()
    train(args.data, args.models_dir)
