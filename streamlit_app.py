"""
Final Streamlit Dashboard for ChatGPT Review Sentiment Analysis
Run:
    streamlit run streamlit_app.py
"""

import json
import os

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from wordcloud import WordCloud

# ---------------------------
# Basic Setup
# ---------------------------
st.set_page_config(page_title='ChatGPT Reviews Sentiment', layout='wide')

DATA_PATH = r'D:\Guvi-miniproject-AI-Powered-Sentiment-Analysis-ChatGPT-Reviews-main\chatgpt_reviews_clean.csv'
MODEL_PATH = r'D:\Guvi-miniproject-AI-Powered-Sentiment-Analysis-ChatGPT-Reviews-main\tfidf_logreg.joblib'
METRICS_PATH = r'D:\Guvi-miniproject-AI-Powered-Sentiment-Analysis-ChatGPT-Reviews-main\metrics.json'  # optional metrics file path


# ---------------------------
# Load Data & Model
# ---------------------------
@st.cache_data
def load_data(path=DATA_PATH):
    """Load preprocessed dataset"""
    if not os.path.exists(path):
        st.error(f"❌ Dataset not found at {path}. Run data_prep.py first.")
        return pd.DataFrame()
    df = pd.read_csv(path)
    df['date_parsed'] = pd.to_datetime(df.get('date_parsed', df.get('date', None)), errors='coerce')
    return df


@st.cache_data
def load_model(path=MODEL_PATH):
    """Load trained model"""
    if os.path.exists(path):
        return joblib.load(path)
    else:
        st.warning("⚠️ Model not found. Run train_model.py first.")
        return None


df = load_data()
model = load_model()


# ---------------------------
# Sidebar Filters
# ---------------------------
st.sidebar.header('🔍 Filters')
min_votes = st.sidebar.number_input('Minimum Helpful Votes', value=0)
platform_filter = st.sidebar.multiselect('Platform', options=df['platform'].dropna().unique().tolist())
location_filter = st.sidebar.multiselect('Location', options=df['location'].dropna().unique().tolist())

filtered = df.copy()
if min_votes > 0:
    filtered = filtered[filtered['helpful_votes'] >= min_votes]
if platform_filter:
    filtered = filtered[filtered['platform'].isin(platform_filter)]
if location_filter:
    filtered = filtered[filtered['location'].isin(location_filter)]


# ---------------------------
# Overview Section
# ---------------------------
st.title('🤖 AI-Powered Sentiment Analysis — ChatGPT Reviews')

st.header('📊 Overview')
cols = st.columns(4)
sent_props = filtered['sentiment'].value_counts(normalize=True).to_dict()

cols[0].metric('Total Reviews', len(filtered))
cols[1].metric('Positive %', f"{sent_props.get('positive', 0)*100:.1f}%")
cols[2].metric('Neutral %', f"{sent_props.get('neutral', 0)*100:.1f}%")
cols[3].metric('Negative %', f"{sent_props.get('negative', 0)*100:.1f}%")

st.markdown("---")


# ---------------------------
# Tabs
# ---------------------------
tabs = st.tabs([
    '📋 Dataset',
    '⭐ Ratings & Helpful Votes',
    '🔠 Keywords & Wordclouds',
    '📈 Trends & Geography',
    '🧠 Model & Prediction',
    '📊 Simple Sentiment Summary'
])

# 1️⃣ Dataset Tab
with tabs[0]:
    st.subheader('Dataset Snapshot')
    st.dataframe(filtered.head(100))

# 2️⃣ Ratings Tab
with tabs[1]:
    st.subheader('Rating Distribution (1–5 Stars)')
    if 'rating' in filtered:
        st.bar_chart(filtered['rating'].value_counts().sort_index())

    st.subheader('Verified vs Non-Verified Users')
    vp = filtered['verified_purchase'].fillna('No').apply(
        lambda x: 'Yes' if str(x).strip().lower() in ['yes', 'true', '1'] else 'No')
    st.bar_chart(vp.value_counts())

    st.subheader('Average Review Length by Rating')
    avg_len = filtered.groupby('rating')['review_length'].mean()
    st.bar_chart(avg_len)

# 3️⃣ Keywords Tab
with tabs[2]:
    st.subheader('Top Keywords by Sentiment')
    for s in ['positive', 'neutral', 'negative']:
        st.markdown(f'**{s.title()} Reviews:**')
        text = ' '.join(filtered[filtered['sentiment'] == s]['clean_review'].dropna().astype(str))
        if text.strip():
            freq = pd.Series(text.split()).value_counts().head(20)
            st.write(freq)
        else:
            st.write('No text available.')

    st.subheader('Wordcloud by Sentiment')
    choice = st.selectbox('Select Sentiment', ['positive', 'neutral', 'negative'])
    text = ' '.join(filtered[filtered['sentiment'] == choice]['clean_review'].dropna().astype(str))
    if text.strip():
        wc = WordCloud(width=800, height=400, background_color='white').generate(text)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(wc, interpolation='bilinear')
        ax.axis('off')
        st.pyplot(fig)
    else:
        st.info('No text to display for this sentiment.')

# 4️⃣ Trends Tab
with tabs[3]:
    st.subheader('Average Rating Over Time (Weekly)')
    if 'date_parsed' in filtered:
        trend = filtered.dropna(subset=['date_parsed']).set_index('date_parsed').resample('W')['rating'].mean()
        st.line_chart(trend)

    st.subheader('Average Rating by Location (Top 15)')
    if 'location' in filtered:
        loc_avg = filtered.groupby('location')['rating'].mean().sort_values(ascending=False).head(15)
        st.bar_chart(loc_avg)

    st.subheader('Platform Comparison (Average Rating)')
    if 'platform' in filtered:
        plat = filtered.groupby('platform')['rating'].mean()
        st.bar_chart(plat)

# 5️⃣ Model Tab
with tabs[4]:
    st.subheader('💬 Predict Sentiment for a Custom Review')
    if model is None:
        st.error('Model not loaded. Please train your model first using train_model.py')
    else:
        user_text = st.text_area('Enter a review:')
        if st.button('Predict'):
            if not user_text.strip():
                st.warning('Please enter some text!')
            else:
                pred = model.predict([user_text])[0]
                st.success(f'Predicted Sentiment: **{pred.upper()}**')

    st.markdown("---")
    st.subheader('📈 View Evaluation Metrics')
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, 'r') as f:
            metrics_data = json.load(f)
        st.json(metrics_data)
    else:
        st.info('Run train_model.py to generate metrics.json.')

# 6️⃣ Simple Summary Tab (from old version)
with tabs[5]:
    st.header('Sentiment Distribution')
    if 'sentiment' in df:
        sent_counts = df['sentiment'].value_counts()
        st.bar_chart(sent_counts)

    st.header('Wordcloud for Selected Sentiment')
    sent_choice = st.selectbox('Choose sentiment for simple view', options=['positive', 'neutral', 'negative'])
    text = ' '.join(df[df['sentiment'] == sent_choice]['clean_review'].astype(str).tolist())
    if text.strip():
        wc = WordCloud(width=800, height=400, background_color='white').generate(text)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(wc, interpolation='bilinear')
        ax.axis('off')
        st.pyplot(fig)
    else:
        st.write('No text to display for this sentiment')

    st.header('Single Review Sentiment Prediction (Quick Test)')
    user_text = st.text_area('Enter review text here:')
    if st.button('Predict (Quick)'):
        if not user_text.strip():
            st.warning('Please enter some text')
        else:
            pred = model.predict([user_text])[0]
            st.success(f'Predicted sentiment: {pred}')

