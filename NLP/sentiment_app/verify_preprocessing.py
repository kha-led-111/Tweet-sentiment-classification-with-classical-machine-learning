"""Check that preprocessing.py holds the same preprocess_text as the notebook.

    python verify_preprocessing.py Assessment_1_extended-xxxxxxxx.ipynb

Compares the function source line by line, then runs both copies on sample
tweets and compares the output. Exit code 0 means they match.
"""

from __future__ import annotations

import inspect
import json
import re
import sys
from pathlib import Path

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize

import preprocessing

SAMPLE_TEXTS = [
    "I love this phone, battery lasts all day :)",
    "worst customer service ever!!! #fail http://t.co/abc123",
    "@someone thanks for the help, 100% appreciated",
    "not good at all, I am disappointed",
    "RT @user: new album drops 3/15 &amp; it is amazing",
    "Café near the office is naïve about prices",
    "  MULTIPLE   spaces\tand a tab  ",
    "",
]


def notebook_cell_source(nb_path):
    """The source of the notebook cell that defines preprocess_text."""
    notebook = json.loads(Path(nb_path).read_text(encoding="utf-8"))
    for index, cell in enumerate(notebook.get("cells", [])):
        source = "".join(cell.get("source", []))
        if "def preprocess_text" in source:
            return index, source
    raise SystemExit(f"No cell in {nb_path} defines preprocess_text.")


def split_cell(source):
    """Split the cell into the setup lines and the function itself."""
    lines = source.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("def preprocess_text"))
    function_lines = [lines[start]]
    for line in lines[start + 1:]:
        if line.strip() == "":
            function_lines.append(line)
            continue
        if not line.startswith((" ", "\t")):
            break
        function_lines.append(line)
    setup_lines = [
        line
        for line in lines[:start]
        if line.startswith(("stop_words", "stemmer", "lemmatizer"))
    ]
    return setup_lines, function_lines


def comparable(lines):
    """Lines with trailing whitespace and blank lines removed."""
    return [line.rstrip() for line in lines if line.strip()]


def first_difference(left, right):
    for number, (a, b) in enumerate(zip(left, right), start=1):
        if a != b:
            return number, a, b
    if len(left) != len(right):
        longer = left if len(left) > len(right) else right
        return min(len(left), len(right)) + 1, "<end>", longer[min(len(left), len(right))]
    return None


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python verify_preprocessing.py <notebook.ipynb>")

    cell_index, cell_source = notebook_cell_source(sys.argv[1])
    setup_lines, function_lines = split_cell(cell_source)

    # 1. Source comparison
    module_setup = [
        line
        for line in inspect.getsource(preprocessing).splitlines()
        if line.startswith(("stop_words", "stemmer", "lemmatizer"))
    ]
    module_function = inspect.getsource(preprocessing.preprocess_text).splitlines()

    pairs = [
        ("setup lines (stop_words, stemmer, lemmatizer)", setup_lines, module_setup),
        ("preprocess_text", function_lines, module_function),
    ]

    source_ok = True
    print(f"Notebook: {sys.argv[1]}, cell {cell_index}")
    for name, notebook_side, module_side in pairs:
        difference = first_difference(comparable(notebook_side), comparable(module_side))
        if difference is None:
            print(f"  source of {name}: identical")
        else:
            source_ok = False
            number, notebook_line, module_line = difference
            print(f"  source of {name}: DIFFERENT at line {number}")
            print(f"    notebook: {notebook_line}")
            print(f"    module:   {module_line}")

    # 2. Output comparison, by running the notebook's own copy
    namespace = {
        "re": re,
        "stopwords": stopwords,
        "word_tokenize": word_tokenize,
        "PorterStemmer": PorterStemmer,
        "WordNetLemmatizer": WordNetLemmatizer,
    }
    exec("\n".join(setup_lines + function_lines), namespace)
    notebook_preprocess = namespace["preprocess_text"]

    mismatches = 0
    for text in SAMPLE_TEXTS:
        expected = notebook_preprocess(text)
        actual = preprocessing.preprocess_text(text)
        if expected != actual:
            mismatches += 1
            print(f"  output differs for {text!r}")
            print(f"    notebook: {expected!r}")
            print(f"    module:   {actual!r}")
    print(f"  outputs: {len(SAMPLE_TEXTS) - mismatches}/{len(SAMPLE_TEXTS)} sample tweets identical")

    if source_ok and mismatches == 0:
        print("MATCH: preprocessing.py is the notebook's preprocess_text.")
        return 0
    print("DIFF: the app would clean text differently from the notebook. Copy the "
          "notebook's cell into preprocessing.py before using the app.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
