
import os
import re
import argparse
import pandas as pd
from langdetect import detect
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ensure required NLTK data
nltk_packages = ["stopwords", "wordnet", "omw-1.4"]
for pkg in nltk_packages:
    try:
        nltk.data.find(f"corpora/{pkg}")
    except LookupError:
        nltk.download(pkg)

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))


def clean_text(text):
    if not isinstance(text, str):
        return ''
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", '', text)
    text = re.sub(r"[^\w\s]", ' ', text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in stop_words and len(t) > 1]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return ' '.join(tokens)


def detect_lang_safe(s):
    try:
        return detect(s) if s and s.strip() else 'unknown'
    except Exception:
        return 'unknown'


def rating_to_sentiment(r):
    try:
        r = float(r)
    except Exception:
        return 'neutral'
    if r <= 2.0:
        return 'negative'
    elif r == 3.0:
        return 'neutral'
    else:
        return 'positive'


def load_and_preprocess(input_path, output_path):
    df = pd.read_csv(input_path)

    expected = ['date', 'title', 'review', 'rating', 'username', 'helpful_votes',
                'review_length', 'platform', 'language', 'location', 'version', 'verified_purchase']
    for col in expected:
        if col not in df.columns:
            df[col] = None

    df['review'] = df['review'].fillna('').astype(str)
    df['clean_review'] = df['review'].apply(clean_text)
    df['review_length'] = df['review_length'].fillna(df['review'].str.len())
    df['helpful_votes'] = pd.to_numeric(df['helpful_votes'], errors='coerce').fillna(0).astype(int)
    df['detected_language'] = df['review'].apply(detect_lang_safe)
    df['language'] = df['language'].fillna(df['detected_language'])
    df['sentiment'] = df['rating'].apply(rating_to_sentiment)

    def parse_date(x):
        try:
            return pd.to_datetime(x)
        except Exception:
            return pd.NaT

    df['date_parsed'] = df['date'].apply(parse_date)

    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    df.to_csv(output_path, index=False)
    print('✅ Saved cleaned data to', output_path)
    return df


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', '-i', default=r'D:\Guvi-miniproject-AI-Powered-Sentiment-Analysis-ChatGPT-Reviews-main\chatgpt_style_reviews_dataset.xlsx - Sheet1.csv', help='Raw dataset CSV')
    parser.add_argument('--output', '-o', default=r'D:\Guvi-miniproject-AI-Powered-Sentiment-Analysis-ChatGPT-Reviews-main\chatgpt_reviews_clean.csv', help='Cleaned output CSV')
    args = parser.parse_args()
    load_and_preprocess(args.input, args.output)
