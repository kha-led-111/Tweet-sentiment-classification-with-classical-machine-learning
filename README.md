# Tweet sentiment classification with classical machine learning

A university NLP project: classify tweets as positive or negative using
sentiment140 and classical models (Multinomial Naive Bayes and a linear SVM)
over Bag of Words and TF-IDF features.

## Table of contents

- [What this project is](#what-this-project-is)
- [Dataset](#dataset)
- [Preprocessing](#preprocessing)
- [Features](#features)
- [Classifiers](#classifiers)
- [Evaluation setup](#evaluation-setup)
- [Results](#results)
  - [100,000 sampled rows](#100000-sampled-rows)
  - [500,000 sampled rows](#500000-sampled-rows)
  - [Reading the two runs together](#reading-the-two-runs-together)
- [Repository layout](#repository-layout)
- [How to run](#how-to-run)
  - [Notebook](#notebook)
  - [Streamlit app](#streamlit-app)
- [A bug worth documenting](#a-bug-worth-documenting)
- [Limitations](#limitations)

## What this project is

The course assessment asked for dataset selection, preprocessing, Bag of Words
and TF-IDF features, n-grams, Naive Bayes and SVM, and evaluation with accuracy,
precision, recall and F-score. All of that is here, in one notebook plus a small
demo app.

The task is binary sentiment classification of English tweets. Four feature and
classifier combinations are trained and compared: Bag of Words and TF-IDF, each
with Multinomial Naive Bayes and with a linear SVM, both feature sets using
unigrams and bigrams.

## Dataset

[sentiment140](https://www.kaggle.com/datasets/kazanova/sentiment140), 1,600,000
tweets. The CSV is loaded with `encoding='latin-1'` and no header row, and only
two of the six columns are kept: column 0 as the target and column 5 as the
text.

The target values in the file are `0` and `4`. They are mapped to `0` and `1` so
the classifiers see an ordinary binary problem. The two classes are balanced,
which the split checks confirm: the 100,000-row held-out set came out 49,875
negative and 50,125 positive, so accuracy is a fair summary and the macro and
weighted scores agree.

**Where the labels come from, and why that matters.** sentiment140 labels are
not human judgements. Each label was inferred from the emoticon in the tweet:
a smiley meant positive, a sad face meant negative. The emoticons were then
stripped out before the dataset was released. So the labels are noisy by
construction: any tweet whose emoticon disagreed with its actual meaning, and
every sarcastic or mixed tweet, carries a wrong label that the model is trained
to reproduce. This puts a ceiling on the metrics below that no amount of
modelling removes.

## Preprocessing

Each tweet goes through `preprocess_text` in this order:

1. Lowercase the text.
2. Regex removal of numbers.
3. Regex removal of `@mentions`.
4. Regex removal of URLs.
5. Regex removal of HTML entities.
6. Regex removal of punctuation.
7. The `#` sign is replaced with a space, so `#happy` becomes `happy`.
8. `word_tokenize` from NLTK.
9. Keep alphabetic tokens only.
10. Remove English stopwords, with an exception kept for `not` and `no`.
11. Porter stemming.

Keeping `not` and `no` is deliberate: without them, "not good" and "good" clean
up to the same token and negation disappears entirely. Stemming collapses
inflections (`loving`, `loved`, `loves` all become `love`), which shrinks the
vocabulary and helps on a sparse text matrix.

## Features

Two vectorizers, both with the same settings:

```python
CountVectorizer(ngram_range=(1, 2), max_features=20000, min_df=2)
TfidfVectorizer(ngram_range=(1, 2), max_features=20000, min_df=2)
```

- `ngram_range=(1, 2)` keeps unigrams and bigrams, so the model can use short
  phrases ("not good", "so happy") and not only single words.
- `max_features=20000` caps the vocabulary to the 20,000 most frequent terms.
- `min_df=2` drops terms that appear in fewer than two documents, which are
  mostly typos and one-off noise.

Each vectorizer is fitted on the training split only, then used to transform the
test split. Fitting on the full dataset would let vocabulary and IDF weights
from the test rows leak into training and would make the reported scores
optimistic.

## Classifiers

- `MultinomialNB()`
- `LinearSVC(random_state=42, max_iter=5000)`

The SVM is the linear one, not the kernel SVC. Kernel SVC needs a kernel matrix
whose size grows with the square of the number of training rows, which on 80,000
tweets means hours of computation. `LinearSVC` works directly on the sparse
matrix and handles the same data in seconds.

## Evaluation setup

An 80/20 stratified split with `random_state=42`, so both classes keep their
proportions in train and test. Reported metrics are accuracy, precision, recall
and F-score, with macro F1 used to rank the four combinations because it weighs
both classes equally instead of letting the majority class carry the score.

## Results

### 100,000 sampled rows

20,000 rows held out. Macro F1, best first:

| Features | Classifier | Macro F1 |
| --- | --- | --- |
| Bag of Words | Multinomial Naive Bayes | 0.7695 |
| TF-IDF | Linear SVM | 0.7688 |
| TF-IDF | Multinomial Naive Bayes | 0.7676 |
| Bag of Words | Linear SVM | 0.7569 |

The top three sit within 0.002 of each other. On 20,000 test rows that gap is
inside sampling noise, so this ranking should not be read as a real ordering.
The only clear gap in this run is the last row: Bag of Words with the linear SVM
scores 0.7569 against 0.7695 for the leader.

### 500,000 sampled rows

100,000 rows held out. Macro F1, best first:

| Features | Classifier | Macro F1 | Accuracy |
| --- | --- | --- | --- |
| TF-IDF | Linear SVM | 0.7892 | 0.7893 |
| Bag of Words | Linear SVM | 0.7860 | |
| Bag of Words | Multinomial Naive Bayes | 0.7787 | |
| TF-IDF | Multinomial Naive Bayes | 0.7768 | |

Accuracy was recorded for the best combination only, 0.7893. The other three
rows are ranked by macro F1, which is the metric used throughout.

### Reading the two runs together

One thing to be careful about: **the two runs do not share a test set.** The
second run sampled 500,000 rows and held out 100,000, so its test rows are a
different, larger sample from the same pool. Every difference between the two
tables therefore mixes two effects: the extra training data, and the change of
test sample. So this is a comparison between two runs, not a controlled
experiment on data size alone.

With that said, the ranking inverted, and that is the interesting part. At
100,000 rows Naive Bayes was on top (0.7695 with Bag of Words). At 500,000 rows
the linear SVM was clearly best (0.7892 with TF-IDF), ahead of Naive Bayes by
more than a point.

The size of the gains points the same way:

- Linear SVM: 0.7688 to 0.7892 with TF-IDF (about two points), and 0.7569 to
  0.7860 with Bag of Words (about three points).
- Naive Bayes: 0.7695 to 0.7787 with Bag of Words, and 0.7676 to 0.7768 with
  TF-IDF. Under one point in both cases.

So Naive Bayes saturates early: its independence assumption and its per-class
word counts get about as much as they can from a few tens of thousands of
tweets, and more data barely helps. The linear SVM keeps improving as the sample
grows, because it is fitting a margin over a much larger feature space and every
extra row gives it a better estimate of where the boundary belongs.

## Repository layout

```text
.
├── Assessment_1.ipynb
├── Assessment_1_extended.ipynb
├── Assessment_1_ablation.ipynb
├── sentiment_app/
│   ├── app.py
│   ├── preprocessing.py
│   ├── verify_preprocessing.py
│   ├── requirements.txt
│   ├── README.md
│   └── .gitignore
├── README.md
└── requirements.txt
```

- `Assessment_1.ipynb`: the assessment notebook. Preprocessing and n-gram Markov
  probability.
- `Assessment_1_extended.ipynb`: adds the train/test split, Bag of Words, TF-IDF,
  n-gram features, both classifiers and the evaluation. This is the file that
  produces the results above.
- `Assessment_1_ablation.ipynb`: one-change-at-a-time experiments against the
  baseline. The experiments are in the repo; their numbers are not reported here
  because they have not been run yet.
- `sentiment_app/`: the Streamlit demo, with its own `README.md` and
  `.gitignore`. `app.py` is the app, `preprocessing.py` holds the same
  `preprocess_text` as the notebook, and `verify_preprocessing.py` checks the two
  agree.
- `README.md`: this file.
- `requirements.txt`: dependencies at the repo root.

The first and third notebooks are optional: the extended notebook and the app do
not depend on them. The two `.joblib` model files are written by the notebook and
are not committed; they are listed in `.gitignore`.

## How to run

### Notebook

The notebook reads `training.csv` from its working directory. Get the CSV from
the sentiment140 dataset on Kaggle (the file there is
`training.1600000.processed.noemoticon.csv`, about 239 MB) and save it next to
the notebook under the name `training.csv`:

```text
Assessment_1_extended.ipynb
training.csv
```

The loader assumes there is no header row, so the file should not start with a
header line. Then open the notebook and run all cells from top to bottom.
Training the full set of combinations takes a while; the runs reported above
used random samples of the loaded rows.

The last cell saves the trained artifacts:

```python
import joblib

joblib.dump(tfidf_ngram_vectorizer, 'tfidf_vectorizer.joblib')
joblib.dump(fitted_models['TF-IDF (1,2)-gram + Linear SVM'], 'best_model.joblib')
```

That writes `tfidf_vectorizer.joblib` and `best_model.joblib` into the notebook's
working directory. The app needs both of them.

### Streamlit app

The app loads those two files, so run the notebook's save cell first. Then copy
`tfidf_vectorizer.joblib` and `best_model.joblib` into `sentiment_app/`, next to
`app.py`, and install the app's dependencies in its own environment.

Windows (cmd or PowerShell):

```bat
cd sentiment_app
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
streamlit run app.py
```

macOS / Linux:

```bash
cd sentiment_app
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Streamlit prints a local URL, usually `http://localhost:8501`. If the two model
files are missing, the app says so and tells you which one it could not find
instead of failing with a traceback.

`sentiment_app/verify_preprocessing.py` checks that the app's copy of
`preprocess_text` is character-for-character identical to the one in the
notebook. It pulls the function out of the notebook JSON, diffs it against the
copy, runs both over a handful of sample tweets, and prints `MATCH` or the line
that differs. Run it after editing either copy, because a drifted preprocessor
changes every prediction without raising anything.

## A bug worth documenting

The first version of the notebook took the first 100,000 rows of the dataset:

```python
df = df.head(100000)
```

That trains and evaluates on a single class. sentiment140 is ordered with the
negative tweets first, so the first 100,000 rows are all negative. The classifier
learns to answer "negative" for everything, and every metric becomes
meaningless: accuracy, precision, recall and F1 all describe one class and say
nothing about whether the model learned anything.

The fix is a random sample instead of a head slice:

```python
df = df.sample(n=100000, random_state=42)
```

Worth remembering as a general check: always look at the class distribution of a
sample before training on it, especially when a dataset is not shuffled.

## Limitations

- **Label noise.** Labels come from emoticons that were stripped before release,
  not from human annotation. Sarcasm, mixed sentiment and emoticons used as
  jokes all produce wrong labels, and the models learn them.
- **Word order is ignored.** Bag of Words and n-grams treat text as a collection
  of terms. Bigrams capture short phrases, but negation over a longer span and
  sarcasm still break the model, and so does anything where the meaning depends
  on the order of the whole sentence.
- **Old vocabulary.** The model was trained on roughly 2010-era tweets. Modern
  slang, new spellings and emoji are out of vocabulary, so the model has nothing
  learned to fall back on for them.
- **The app's margin is not a probability.** `LinearSVC` has no `predict_proba`.
  The number the app shows is the signed distance from the decision boundary, so
  a large value means "confidently on this side", not "this class with 90%
  probability". The two should not be read interchangeably.
