# app_compare.py
import streamlit as st
import pandas as pd
import numpy as np
import re
import time
from io import StringIO

import matplotlib.pyplot as plt
from wordcloud import WordCloud

from googleapiclient.discovery import build

# TextBlob baseline (fallback)
from textblob import Blobber
from textblob.sentiments import NaiveBayesAnalyzer

# Sklearn MNB (when labeled CSV available)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# RoBERTa
from transformers import pipeline

# NLTK for TextBlob NB corpora (download once)
import nltk

st.set_page_config(
    page_title="YouTube Sentiment: Naïve Bayes vs RoBERTa",
    page_icon="📊",
    layout="wide",
)

# ----------------------------
# Secrets & YouTube Key
# ----------------------------
API_KEY = None
if "api" in st.secrets and "youtube_api_key" in st.secrets["api"]:
    API_KEY = st.secrets["api"]["youtube_api_key"]

with st.sidebar:
    st.markdown("### 🔑 YouTube API Key")
    if API_KEY:
        st.success("Found in secrets.")
    else:
        API_KEY = st.text_input("Enter YouTube Data API v3 key", type="password")

# ----------------------------
# Helpers
# ----------------------------
_url_pat = re.compile(r"http\S+")


def clean_text(s: str) -> str:
    s = str(s)
    s = _url_pat.sub("", s)
    s = s.replace("\n", " ").strip()
    return s


def extract_video_id(url: str) -> str | None:
    if "watch?v=" in url:
        return url.split("watch?v=")[-1][:11]
    if "youtu.be/" in url:
        return url.split("youtu.be/")[-1][:11]
    return None


def fetch_youtube_comments(
    video_id: str, api_key: str, max_comments: int = 200
) -> list[str]:
    yt = build("youtube", "v3", developerKey=api_key)
    comments = []
    req = yt.commentThreads().list(
        part="snippet",
        videoId=video_id,
        maxResults=min(max_comments, 100),
        textFormat="plainText",
    )
    resp = req.execute()
    while resp:
        for item in resp.get("items", []):
            txt = item["snippet"]["topLevelComment"]["snippet"]["textDisplay"]
            comments.append(txt)
        if "nextPageToken" in resp and len(comments) < max_comments:
            resp = (
                yt.commentThreads()
                .list(
                    part="snippet",
                    videoId=video_id,
                    maxResults=min(max_comments - len(comments), 100),
                    textFormat="plainText",
                    pageToken=resp["nextPageToken"],
                )
                .execute()
            )
        else:
            break
    return comments


@st.cache_resource(show_spinner=False)
def ensure_nltk():
    try:
        nltk.data.find("corpora/movie_reviews")
    except LookupError:
        nltk.download("movie_reviews")
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt")


@st.cache_resource(show_spinner=True)
def load_textblob_nb():
    ensure_nltk()
    return Blobber(analyzer=NaiveBayesAnalyzer())


@st.cache_resource(show_spinner=True)
def load_roberta():
    clf = pipeline(
        "sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment"
    )
    label_map = {"LABEL_0": "negative", "LABEL_1": "neutral", "LABEL_2": "positive"}
    return clf, label_map


def build_mnb_pipeline():
    return SkPipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9)),
            ("mnb", MultinomialNB()),
        ]
    )


def pie_and_wordcloud(texts, labels, title_prefix=""):
    counts = pd.Series(labels).value_counts()
    fig1, ax1 = plt.subplots()
    ax1.pie(counts.values, labels=counts.index, autopct="%1.1f%%", startangle=90)
    ax1.axis("equal")
    st.subheader(f"{title_prefix} Sentiment Distribution")
    st.pyplot(fig1)

    st.subheader(f"{title_prefix} Word Cloud")
    wc_text = " ".join([t for t in texts if isinstance(t, str)])
    if wc_text.strip():
        wc = WordCloud(width=800, height=400, background_color="white").generate(
            wc_text
        )
        plt.figure(figsize=(10, 5))
        plt.imshow(wc, interpolation="bilinear")
        plt.axis("off")
        st.pyplot(plt)
    else:
        st.info("No text available for Word Cloud.")


# ----------------------------
# UI
# ----------------------------
st.title("📺 YouTube Comment Sentiment — Baseline Naïve Bayes vs RoBERTa")

tab_nb, tab_rb = st.tabs(
    ["🧪 Baseline: Naïve Bayes (MNB/TextBlob)", "🤖 RoBERTa (HuggingFace)"]
)

# -------------------------------------------
# TAB A: BASELINE
# -------------------------------------------
with tab_nb:
    st.header("Baseline: Multinomial Naïve Bayes (or TextBlob NB fallback)")
    st.caption(
        "If you upload a labeled CSV (`text,label`), we train TF-IDF + MultinomialNB. Otherwise we use TextBlob’s NaiveBayesAnalyzer (no training)."
    )

    source = st.radio("Input source", ["YouTube URL", "Upload CSV"], horizontal=True)

    comments = []
    df_uploaded = None

    if source == "YouTube URL":
        url = st.text_input("Paste YouTube Video URL")
        maxc = st.slider("Max comments", 50, 500, 200, 50)
        if st.button("Fetch Comments (Baseline)"):
            if not API_KEY:
                st.error("YouTube API key missing.")
            else:
                vid = extract_video_id(url)
                if not vid:
                    st.error("Invalid YouTube URL.")
                else:
                    with st.spinner("Fetching comments..."):
                        comments = fetch_youtube_comments(vid, API_KEY, maxc)
                    if not comments:
                        st.warning("No comments fetched.")
                    else:
                        st.success(f"Fetched {len(comments)} comments.")
                        st.dataframe(pd.DataFrame({"comment": comments}).head())

    else:
        uploaded = st.file_uploader(
            "Upload CSV",
            type="csv",
            help="Unlabeled inference: column `comment`\nLabeled training: columns `text,label`",
        )
        if uploaded is not None:
            df_uploaded = pd.read_csv(uploaded)
            df_uploaded.columns = [c.strip().lower() for c in df_uploaded.columns]
            st.write("Detected columns:", list(df_uploaded.columns))
            st.dataframe(df_uploaded.head())

    st.divider()
    st.subheader("Run Baseline")

    mode = st.radio(
        "Mode", ["Auto (MNB if labeled)", "Force TextBlob NB"], horizontal=True
    )

    if st.button("Run Baseline"):
        texts = []
        labels_true = None

        if df_uploaded is not None:
            if (
                "text" in df_uploaded.columns
                and "label" in df_uploaded.columns
                and mode == "Auto (MNB if labeled)"
            ):
                st.info("Training MultinomialNB on your labeled data...")
                df_train = df_uploaded.dropna(subset=["text", "label"]).copy()
                df_train["text_clean"] = df_train["text"].astype(str).apply(clean_text)
                X = df_train["text_clean"].tolist()
                y = df_train["label"].astype(str).tolist()

                mnb = build_mnb_pipeline()
                mnb.fit(X, y)
                st.success(f"Trained MNB on {len(X)} rows.")

                if "comment" in df_uploaded.columns:
                    texts = (
                        df_uploaded["comment"].astype(str).apply(clean_text).tolist()
                    )
                else:
                    texts = df_train["text_clean"].tolist()
                    labels_true = y

                y_pred = mnb.predict(texts)
                st.subheader("Sample predictions")
                st.dataframe(
                    pd.DataFrame({"text": texts[:10], "baseline_pred": y_pred[:10]})
                )

                if labels_true is not None and len(labels_true) == len(y_pred):
                    acc = accuracy_score(labels_true, y_pred)
                    pr, rc, f1, _ = precision_recall_fscore_support(
                        labels_true, y_pred, average="weighted", zero_division=0
                    )
                    st.metric("Accuracy (MNB)", f"{acc*100:.2f}%")
                    st.write(f"Precision: {pr:.3f} | Recall: {rc:.3f} | F1: {f1:.3f}")

                pie_and_wordcloud(texts, y_pred, "Baseline (MNB)")
                out_df = pd.DataFrame({"text": texts, "baseline_sentiment": y_pred})
                st.download_button(
                    "Download Baseline Results (CSV)",
                    out_df.to_csv(index=False),
                    "baseline_results.csv",
                    "text/csv",
                )

            else:
                if "comment" not in df_uploaded.columns:
                    st.error("No `comment` column found for inference.")
                else:
                    texts = (
                        df_uploaded["comment"].astype(str).apply(clean_text).tolist()
                    )
                    tb = load_textblob_nb()
                    preds, conf = [], []
                    with st.spinner("Running TextBlob Naive Bayes..."):
                        for t in texts:
                            a = tb(t).sentiment
                            preds.append(
                                "positive" if a.classification == "pos" else "negative"
                            )
                            conf.append(max(a.p_pos, a.p_neg))
                    st.subheader("Sample predictions (TextBlob NB)")
                    st.dataframe(
                        pd.DataFrame(
                            {
                                "text": texts[:10],
                                "baseline_pred": preds[:10],
                                "confidence": [round(x, 4) for x in conf[:10]],
                            }
                        )
                    )
                    pie_and_wordcloud(texts, preds, "Baseline (TextBlob NB)")
                    out_df = pd.DataFrame(
                        {
                            "text": texts,
                            "baseline_sentiment": preds,
                            "baseline_confidence": conf,
                        }
                    )
                    st.download_button(
                        "Download Baseline Results (CSV)",
                        out_df.to_csv(index=False),
                        "baseline_results.csv",
                        "text/csv",
                    )

        else:
            if not comments:
                st.error(
                    "No comments available. Fetch from YouTube or upload CSV first."
                )
            else:
                texts = [clean_text(c) for c in comments]
                tb = load_textblob_nb()
                preds, conf = [], []
                with st.spinner("Running TextBlob Naive Bayes..."):
                    for t in texts:
                        a = tb(t).sentiment
                        preds.append(
                            "positive" if a.classification == "pos" else "negative"
                        )
                        conf.append(max(a.p_pos, a.p_neg))
                st.subheader("Sample predictions (TextBlob NB)")
                st.dataframe(
                    pd.DataFrame(
                        {
                            "text": texts[:10],
                            "baseline_pred": preds[:10],
                            "confidence": [round(x, 4) for x in conf[:10]],
                        }
                    )
                )
                pie_and_wordcloud(texts, preds, "Baseline (TextBlob NB)")
                out_df = pd.DataFrame(
                    {
                        "text": texts,
                        "baseline_sentiment": preds,
                        "baseline_confidence": conf,
                    }
                )
                st.download_button(
                    "Download Baseline Results (CSV)",
                    out_df.to_csv(index=False),
                    "baseline_results.csv",
                    "text/csv",
                )

# -------------------------------------------
# TAB B: RoBERTa
# -------------------------------------------
with tab_rb:
    st.header("RoBERTa (cardiffnlp/twitter-roberta-base-sentiment)")
    st.caption("Outputs Positive / Neutral / Negative with confidence.")

    clf, label_map = load_roberta()

    source2 = st.radio(
        "Input source", ["YouTube URL", "Upload CSV"], key="rb_src", horizontal=True
    )
    comments2 = []
    df2 = None

    if source2 == "YouTube URL":
        url2 = st.text_input("Paste YouTube Video URL", key="rb_url")
        maxc2 = st.slider("Max comments", 50, 500, 200, 50, key="rb_maxc")
        if st.button("Fetch Comments (RoBERTa)"):
            if not API_KEY:
                st.error("YouTube API key missing.")
            else:
                vid2 = extract_video_id(url2)
                if not vid2:
                    st.error("Invalid YouTube URL.")
                else:
                    with st.spinner("Fetching comments..."):
                        comments2 = fetch_youtube_comments(vid2, API_KEY, maxc2)
                    if not comments2:
                        st.warning("No comments fetched.")
                    else:
                        st.success(f"Fetched {len(comments2)} comments.")
                        st.dataframe(pd.DataFrame({"comment": comments2}).head())
    else:
        uploaded2 = st.file_uploader(
            "Upload CSV",
            type="csv",
            key="rb_file",
            help="Use a `comment` column for inference.",
        )
        if uploaded2 is not None:
            df2 = pd.read_csv(uploaded2)
            df2.columns = [c.strip().lower() for c in df2.columns]
            st.write("Detected columns:", list(df2.columns))
            st.dataframe(df2.head())

    st.divider()
    if st.button("Run RoBERTa"):
        texts = []
        if df2 is not None:
            if "comment" not in df2.columns:
                st.error("No `comment` column found.")
            else:
                texts = df2["comment"].astype(str).apply(clean_text).tolist()
        else:
            if not comments2:
                st.error(
                    "No comments available. Fetch from YouTube or upload CSV first."
                )
            else:
                texts = [clean_text(c) for c in comments2]

        if texts:
            labels, scores = [], []
            with st.spinner("Running RoBERTa..."):
                for t in texts:
                    res = clf(t)[0]
                    labels.append(label_map.get(res["label"], "unknown"))
                    scores.append(float(res["score"]))
            st.subheader("Sample predictions")
            st.dataframe(
                pd.DataFrame(
                    {
                        "text": texts[:10],
                        "roberta_label": labels[:10],
                        "confidence": [round(s, 4) for s in scores[:10]],
                    }
                )
            )
            pie_and_wordcloud(texts, labels, "RoBERTa")
            out_df = pd.DataFrame(
                {"text": texts, "roberta_label": labels, "roberta_confidence": scores}
            )
            st.download_button(
                "Download RoBERTa Results (CSV)",
                out_df.to_csv(index=False),
                "roberta_results.csv",
                "text/csv",
            )

st.caption("© Sentiment Comparison — Naïve Bayes vs RoBERTa")
