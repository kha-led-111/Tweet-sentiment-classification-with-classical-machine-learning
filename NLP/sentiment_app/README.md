# Tweet sentiment demo

A small Streamlit app that runs the model from the notebook: type a tweet, get
positive or negative, see which terms pushed the decision, and score a batch of
tweets with a CSV download.

It loads the two files the notebook's save cell writes, so the numbers you demo
come from your own trained model, not from a copy.

## What it needs

- Python 3.10 or newer
- These two files, in the same folder as `app.py`:
  - `tfidf_vectorizer.joblib` - the fitted `tfidf_ngram_vectorizer`
  - `best_model.joblib` - the fitted LinearSVC

The app looks for them next to `app.py`, so it does not matter which folder you
start it from.

## Run it

```bash
cd sentiment_app
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Streamlit prints a local URL, normally http://localhost:8501, and opens it.

If the two `.joblib` files are not there yet, the app opens on a panel that
names both files and tells you to run the notebook's save cell. That is the
expected first screen, not a crash. Run the cell, copy the two files into this
folder, and reload the page.

## Check that the preprocessing matches the notebook

The model only ever sees text that has been through `preprocess_text`. If the
copy in `preprocessing.py` differs from the notebook's copy by one regex, every
prediction drifts and nothing warns you. To prove the two are the same:

```bash
python verify_preprocessing.py Assessment_1_extended-xxxxxxxx.ipynb
```

It pulls the function out of the notebook, compares it line by line with the
copy in `preprocessing.py`, and runs both on sample tweets. It prints `MATCH`
or the exact line that differs. Run it once after any edit to either copy.

## Using it

**Single tweet.** Type or paste one tweet, press Predict. You get the label, the
decision margin, and two tables: the terms that pushed toward positive and the
terms that pushed toward negative. Each term shows the classifier's weight for
it, its TF-IDF value in this tweet, and the product of the two. Those products
plus the intercept add up to exactly the margin, so the table is the decision,
not a guess about it.

**Batch.** Paste one tweet per line, or upload a CSV with a text column (the app
picks the column named `text` if there is one, otherwise the first column, and
lets you change it). You get a table of text, label and margin, plus a CSV
download.

## Notes

- **The margin is not a probability.** It is the signed distance from the
  decision boundary: the sign says which side, the size says how far. LinearSVC
  has no `predict_proba`. A margin of 0.4 is further from the boundary than
  0.05, but it does not mean 80% confident.
- **scikit-learn version.** The `.joblib` files were written by the
  scikit-learn in your notebook. `requirements.txt` pins the version this app
  was tested with. If yours differs you may see an `InconsistentVersionWarning`
  on load, and in rare cases a load error; install the version your notebook
  used, or refit and re-save from the notebook with this environment.
- **NLTK data.** `preprocess_text` needs NLTK's `punkt`, `punkt_tab` and
  `stopwords` data. The app downloads them on first run. If you are offline and
  they are missing, it says so and gives you the command to run.
- **Model files are not in the repo.** `.gitignore` excludes the `.joblib`
  files and `training.csv`.
