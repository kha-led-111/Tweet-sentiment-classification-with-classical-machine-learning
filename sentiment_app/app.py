"""Streamlit demo for the sentiment140 assessment project.

Run it in the folder that holds the two files the notebook's save cell writes:

    tfidf_vectorizer.joblib    the fitted tfidf_ngram_vectorizer
    best_model.joblib          the fitted LinearSVC

    streamlit run app.py
"""

from __future__ import annotations

import io
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
VECTORIZER_FILE = APP_DIR / "tfidf_vectorizer.joblib"
MODEL_FILE = APP_DIR / "best_model.joblib"

# Numbers from Khaled's own notebook run (sentiment140, 500,000-tweet sample,
# 80/20 stratified split, 100,000 tweets held out for testing). Every place the
# app shows a metric reads it from here, so there is one number to change.
RUN_METRICS = {
    "macro_f1": 0.7892,
    "accuracy": 0.7893,
    "training_sample_rows": 500000,
    "test_rows": 100000,
    "vectorizer": "TfidfVectorizer(ngram_range=(1, 2), max_features=20000, min_df=2)",
    "classifier": "LinearSVC(random_state=42, max_iter=5000)",
    "source": "Khaled's notebook run on sentiment140",
}

# sentiment140 targets are 0 and 4; the notebook maps them to 0 (negative) and
# 1 (positive) before training, so the fitted classifier's classes are 0 and 1.
CLASS_NAMES = {0: "negative", 1: "positive"}

try:
    from preprocessing import ensure_nltk_data, preprocess_text

    PREPROCESS_IMPORT_ERROR = None
except Exception as exc:  # nltk missing, or its data missing and offline
    ensure_nltk_data = None
    preprocess_text = None
    PREPROCESS_IMPORT_ERROR = exc


# ---------------------------------------------------------------------------
# Model loading and prediction logic (no Streamlit calls in here, so it can be
# tested without a browser)
# ---------------------------------------------------------------------------
def missing_model_files():
    """Names of the model files that are not in the app folder."""
    return [path.name for path in (VECTORIZER_FILE, MODEL_FILE) if not path.is_file()]


@st.cache_resource(show_spinner="Loading the model...")
def load_models():
    """Load the vectoriser and the classifier once per process."""
    vectorizer = joblib.load(VECTORIZER_FILE)
    model = joblib.load(MODEL_FILE)
    return vectorizer, model


def label_for(class_value):
    """Turn the classifier's class value into a word."""
    try:
        key = int(class_value)
    except (TypeError, ValueError):
        return str(class_value)
    return CLASS_NAMES.get(key, str(class_value))


def _margin(scores):
    """The signed distance from the boundary, for a binary classifier."""
    scores = np.asarray(scores)
    if scores.ndim != 1:
        raise ValueError(
            "This app expects a binary classifier (two classes), but the loaded "
            "model returns one score per class."
        )
    return float(scores[0])


def predict_one(text, vectorizer, model):
    """Label and margin for a single tweet."""
    cleaned = preprocess_text(text)
    matrix = vectorizer.transform([cleaned])
    margin = _margin(model.decision_function(matrix))
    class_value = model.predict(matrix)[0]
    return {
        "cleaned": cleaned,
        "label": label_for(class_value),
        "class_value": class_value,
        "margin": margin,
    }


def explain(text, vectorizer, model, top_n=10):
    """The terms that moved this decision, with weight x TF-IDF value."""
    cleaned = preprocess_text(text)
    matrix = vectorizer.transform([cleaned])
    coef = model.coef_
    if getattr(coef, "shape", (0,))[0] != 1:
        raise ValueError(
            "This app expects a binary classifier (one coefficient row per feature)."
        )

    weights = coef[0]
    row = matrix.tocsr()
    feature_ids = row.indices
    tfidf_values = row.data
    names = vectorizer.get_feature_names_out()

    frame = pd.DataFrame(
        {
            "term": names[feature_ids],
            "weight": weights[feature_ids],
            "tfidf": tfidf_values,
            "contribution": weights[feature_ids] * tfidf_values,
        }
    )
    positive = (
        frame[frame["contribution"] > 0]
        .sort_values("contribution", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    negative = (
        frame[frame["contribution"] < 0]
        .sort_values("contribution", ascending=True)
        .head(top_n)
        .reset_index(drop=True)
    )
    margin = _margin(model.decision_function(matrix))
    intercept = float(np.ravel(model.intercept_)[0])
    return {
        "cleaned": cleaned,
        "margin": margin,
        "positive": positive,
        "negative": negative,
        "contribution_sum": float(frame["contribution"].sum()),
        "intercept": intercept,
    }


def predict_batch(texts, vectorizer, model):
    """Label and margin for a list of tweets, as a DataFrame."""
    cleaned = [preprocess_text(text) for text in texts]
    matrix = vectorizer.transform(cleaned)
    scores = np.asarray(model.decision_function(matrix))
    if scores.ndim != 1:
        raise ValueError(
            "This app expects a binary classifier (two classes), but the loaded "
            "model returns one score per class."
        )
    predicted = model.predict(matrix)
    return pd.DataFrame(
        {
            "text": list(texts),
            "label": [label_for(value) for value in predicted],
            "margin": [float(score) for score in scores],
        }
    )


def to_csv_bytes(frame):
    """A DataFrame as UTF-8 CSV bytes, for the download button."""
    return frame.to_csv(index=False).encode("utf-8")


def split_lines(raw):
    """One tweet per non-empty line."""
    return [line.strip() for line in raw.splitlines() if line.strip()]


def read_uploaded_csv(data):
    """Read an uploaded CSV, falling back to latin-1 for sentiment140 files."""
    try:
        return pd.read_csv(io.BytesIO(data))
    except UnicodeDecodeError:
        return pd.read_csv(io.BytesIO(data), encoding="latin-1")


def pick_text_column(frame):
    """The column holding the tweets: 'text' if it exists, else the first one."""
    if "text" in frame.columns:
        return "text"
    return frame.columns[0]


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------
def render_missing_files():
    st.subheader("Model files not found")
    st.markdown(
        "This app predicts with the model your notebook saves. The two files are "
        "not in this folder yet, so there is nothing loaded to predict with. "
        "This is expected until the save cell has run."
    )
    st.markdown(f"Looking in `{APP_DIR}`:")
    for path in (VECTORIZER_FILE, MODEL_FILE):
        if path.is_file():
            st.markdown(f"- `{path.name}` found")
        else:
            st.markdown(f"- `{path.name}` **missing**")

    st.markdown(
        "**What to do:** open the notebook, run the save cell (the one that ends "
        "with `joblib.dump`), then copy the two files into the folder above and "
        "reload this page. The cell must save the fitted `tfidf_ngram_vectorizer` "
        "and the fitted LinearSVC."
    )
    st.code(
        "import joblib\n"
        "\n"
        "joblib.dump(tfidf_ngram_vectorizer, 'tfidf_vectorizer.joblib')\n"
        "joblib.dump(fitted_models['TF-IDF (1,2)-gram + Linear SVM'], 'best_model.joblib')\n",
        language="python",
    )
    st.caption(
        "The notebook writes them into its own working folder. If you run the "
        "notebook in Colab, download both files from the file browser first."
    )


def render_nltk_error(error):
    st.subheader("NLTK data is missing")
    st.markdown(
        "The app cleans text with the notebook's `preprocess_text`, which needs "
        "NLTK's tokenizer and stopword lists. Those are not installed, and the "
        "app could not download them."
    )
    st.code("python -m nltk.downloader punkt punkt_tab stopwords", language="bash")
    st.caption(f"Detail: {error}")


def render_load_error(error):
    st.subheader("The model files could not be loaded")
    st.markdown(
        "Both files are in the folder, but loading them failed. The usual cause "
        "is a scikit-learn version mismatch: the files were saved by the "
        "notebook's scikit-learn, and this environment has a different one."
    )
    st.code("pip install -r requirements.txt", language="bash")
    st.caption(f"Detail: {type(error).__name__}: {error}")


def render_model_info(vectorizer, model):
    with st.sidebar:
        st.header("Model")
        st.markdown("**Vectoriser** `TfidfVectorizer`")
        st.caption(RUN_METRICS["vectorizer"])
        st.markdown("**Classifier** `LinearSVC`")
        st.caption(RUN_METRICS["classifier"])

        try:
            feature_count = f"{len(vectorizer.get_feature_names_out()):,}"
        except Exception:
            feature_count = "unavailable"
        st.markdown(f"**Features:** {feature_count}")

        try:
            classes = list(model.classes_)
            order = ", ".join(f"{value} = {label_for(value)}" for value in classes)
        except Exception:
            order = "unavailable"
        st.markdown(f"**Class order:** {order}")

        st.divider()
        st.markdown("**Metrics from his run**")
        st.metric("Macro F1", f"{RUN_METRICS['macro_f1']:.4f}")
        st.metric("Accuracy", f"{RUN_METRICS['accuracy']:.4f}")
        st.metric("Training sample", f"{RUN_METRICS['training_sample_rows']:,} tweets")
        st.caption(
            f"80/20 stratified split, {RUN_METRICS['test_rows']:,} tweets held out "
            f"for testing. Source: {RUN_METRICS['source']}."
        )
        with st.expander("Raw numbers"):
            st.json(RUN_METRICS)


def render_explanation(result):
    st.markdown("#### Why this decision")
    st.caption(
        "Each row is a term from this tweet. `weight` is the classifier's "
        "coefficient for it, `tfidf` is how strongly the term appears here, and "
        "`weight x tfidf` is how much it moved the margin."
    )
    left, right = st.columns(2)
    with left:
        st.markdown("**Pushing toward positive**")
        if result["positive"].empty:
            st.caption("No term in this tweet pushed toward positive.")
        else:
            st.dataframe(
                result["positive"][["term", "weight", "tfidf", "contribution"]],
                hide_index=True,
                column_config={
                    "weight": st.column_config.NumberColumn(format="%.4f"),
                    "tfidf": st.column_config.NumberColumn(format="%.4f"),
                    "contribution": st.column_config.NumberColumn(format="%+.4f"),
                },
            )
    with right:
        st.markdown("**Pushing toward negative**")
        if result["negative"].empty:
            st.caption("No term in this tweet pushed toward negative.")
        else:
            st.dataframe(
                result["negative"][["term", "weight", "tfidf", "contribution"]],
                hide_index=True,
                column_config={
                    "weight": st.column_config.NumberColumn(format="%.4f"),
                    "tfidf": st.column_config.NumberColumn(format="%.4f"),
                    "contribution": st.column_config.NumberColumn(format="%+.4f"),
                },
            )

    with st.expander("See it as a chart, and the arithmetic"):
        chart = pd.concat([result["positive"], result["negative"]], ignore_index=True)
        if chart.empty:
            st.caption("Nothing to chart: no term in this tweet is in the vocabulary.")
        else:
            chart = chart.sort_values("contribution")
            st.bar_chart(chart.set_index("term")["contribution"])
        st.caption(
            f"Sum of the term contributions {result['contribution_sum']:+.4f} plus "
            f"the intercept {result['intercept']:+.4f} = margin "
            f"{result['margin']:+.4f}."
        )
    with st.expander("Cleaned text the model actually saw"):
        st.code(result["cleaned"] or "(empty after preprocessing)", language="text")


def render_single_tab(vectorizer, model):
    text = st.text_area(
        "Tweet",
        height=120,
        placeholder="Type or paste one tweet, then press Predict.",
        key="single_text",
    )
    if st.button("Predict", type="primary", key="single_predict"):
        if not text.strip():
            st.session_state["single_result"] = None
            st.warning("Type a tweet first.")
        else:
            try:
                prediction = predict_one(text, vectorizer, model)
                prediction["explanation"] = explain(text, vectorizer, model)
                st.session_state["single_result"] = prediction
            except Exception as error:
                st.session_state["single_result"] = None
                st.error(f"Prediction failed: {error}")

    result = st.session_state.get("single_result")
    if not result:
        return

    if result["label"] == "positive":
        st.success("Predicted: **positive**")
    elif result["label"] == "negative":
        st.error("Predicted: **negative**")
    else:
        st.info(f"Predicted: **{result['label']}**")

    margin_col, cleaned_col = st.columns([1, 3])
    with margin_col:
        st.metric("Decision margin", f"{result['margin']:+.3f}")
    with cleaned_col:
        st.caption(
            "The margin is the signed distance from the decision boundary: the "
            "sign says which side, the size says how far. It is not a "
            "probability. LinearSVC has no `predict_proba`, so a margin of 0.4 "
            "does not mean 80% confident; it only means further from the "
            "boundary than 0.05."
        )
    render_explanation(result["explanation"])


def render_batch_tab(vectorizer, model):
    raw = st.text_area(
        "One tweet per line",
        height=180,
        placeholder="I love this phone\nworst flight ever, never again",
        key="batch_text",
    )
    uploaded = st.file_uploader(
        "Or upload a CSV with a text column", type=["csv"], key="batch_file"
    )

    texts = []
    if uploaded is not None:
        try:
            frame = read_uploaded_csv(uploaded.getvalue())
        except Exception as error:
            st.error(f"That file could not be read as a CSV: {error}")
            return
        if frame.empty or len(frame.columns) == 0:
            st.error("That CSV has no rows.")
            return
        column = pick_text_column(frame)
        if len(frame.columns) > 1:
            column = st.selectbox(
                "Column with the tweets",
                list(frame.columns),
                index=list(frame.columns).index(column),
                key="batch_column",
            )
        texts = [str(value) for value in frame[column].dropna().tolist()]
        st.caption(f"Using column `{column}`: {len(texts):,} tweets.")
    else:
        texts = split_lines(raw)

    if st.button("Predict batch", type="primary", key="batch_predict"):
        if not texts:
            st.session_state["batch_result"] = None
            st.warning("Paste some tweets or upload a CSV first.")
        else:
            try:
                st.session_state["batch_result"] = predict_batch(texts, vectorizer, model)
            except Exception as error:
                st.session_state["batch_result"] = None
                st.error(f"Prediction failed: {error}")

    frame = st.session_state.get("batch_result")
    if frame is None:
        return

    positives = int((frame["label"] == "positive").sum())
    st.caption(
        f"{len(frame):,} tweets: {positives:,} positive, "
        f"{len(frame) - positives:,} negative. Margin is the signed distance "
        "from the boundary, not a probability."
    )
    st.dataframe(
        frame,
        hide_index=True,
        column_config={
            "text": st.column_config.TextColumn(width="large"),
            "margin": st.column_config.NumberColumn(format="%+.4f"),
        },
    )
    st.download_button(
        "Download results as CSV",
        data=to_csv_bytes(frame),
        file_name="predictions.csv",
        mime="text/csv",
        key="batch_download",
    )


def render_how_it_works():
    with st.expander("How it works"):
        st.markdown(
            "The tweet is cleaned by the same `preprocess_text` function the "
            "notebook used: numbers, @mentions, links, HTML entities and "
            "punctuation are removed, the text is lowercased and split into "
            "words, common English stopwords are dropped (except `not` and "
            "`no`, which carry sentiment), and every remaining word is reduced "
            "to its stem, so `running` becomes `run` and `batteries` becomes "
            "`batteri`."
        )
        st.markdown(
            "The cleaned text is turned into numbers by the TF-IDF vectoriser "
            "that was fitted on the training split. Each unigram and bigram in "
            "the 20,000-term vocabulary gets a weight: high when the term is "
            "frequent in this tweet but rare across the training corpus. The "
            "LinearSVC then places one straight boundary through that "
            "20,000-dimensional space, and the side of the boundary a tweet "
            "falls on decides the label."
        )
        st.markdown(
            "The decision margin is the signed distance to that boundary. A "
            "positive margin means the positive side, a negative margin the "
            "negative side, and a larger number means further from the "
            "boundary. It is not a probability: LinearSVC is a maximum-margin "
            "classifier with no `predict_proba`."
        )
        st.markdown(
            "The explanation multiplies the classifier's coefficient for each "
            "term present in the tweet by that term's TF-IDF value. Those "
            "products, plus the intercept, add up to exactly the margin, so the "
            "tables show where the decision came from rather than a guess about "
            "why."
        )


def main():
    st.set_page_config(
        page_title="Tweet sentiment demo",
        page_icon="🐦",
        layout="wide",
    )
    st.title("Tweet sentiment demo")
    st.caption(
        "TF-IDF (1, 2)-grams + LinearSVC, trained on a 500,000-tweet sample of "
        "sentiment140. Positive or negative, with the terms that decided it."
    )

    if PREPROCESS_IMPORT_ERROR is not None:
        render_nltk_error(PREPROCESS_IMPORT_ERROR)
        return

    if missing_model_files():
        render_missing_files()
        return

    try:
        vectorizer, model = load_models()
    except Exception as error:
        render_load_error(error)
        return

    render_model_info(vectorizer, model)

    single_tab, batch_tab = st.tabs(["Single tweet", "Batch"])
    with single_tab:
        render_single_tab(vectorizer, model)
    with batch_tab:
        render_batch_tab(vectorizer, model)

    render_how_it_works()


if __name__ == "__main__":
    main()
