# StyleSense Review Recommendation Predictor

A machine learning pipeline that predicts whether a customer recommends a clothing
product based on their review text and associated metadata. Built as part of the
Udacity Data Scientist Nanodegree (Pipelines project).

## Project Overview

**Scenario:** StyleSense is a women's clothing online retailer experiencing rapid
growth. As new customers flood in, many leave reviews with rich text feedback but
omit the explicit "recommend" indicator. This project builds a model that fills
in those missing recommendations, helping StyleSense identify dissatisfied
customers and trending products.

**Problem type:** Binary classification (recommend / don't recommend).

**Approach:** A scikit-learn `Pipeline` that combines preprocessing for numerical,
categorical, and text features into a single object, with a `RandomForestClassifier`
as the final estimator. Text features are processed with spaCy lemmatization
followed by TF-IDF vectorization, alongside character-count features capturing
stylistic emphasis (exclamation marks, question marks, spacing).

## Repository Structure

```
dsnd-pipelines-project/
├── starter/
│   ├── data/
│   │   └── reviews.csv          # 18,442 anonymized customer reviews
│   ├── starter.ipynb            # Main notebook (EDA + pipeline + evaluation)
│   └── README.md                # Starter notes (Udacity)
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── LICENSE.txt
└── .gitignore
```

## Getting Started

### Dependencies

- Python 3.10+
- scikit-learn
- pandas
- spacy
- notebook (Jupyter)

The exact list is in `requirements.txt`. The spaCy English model `en_core_web_sm`
must be downloaded separately (see Installation).

### Installation

Clone the repository and set up a virtual environment:

```bash
git clone <repo-url>
cd dsnd-pipelines-project

# Create and activate virtual environment (Windows PowerShell)
python -m venv venv
venv\Scripts\activate

# (macOS / Linux)
# python -m venv venv
# source venv/bin/activate

# Install dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Download the spaCy English model
python -m spacy download en_core_web_sm
```

### Running the Notebook

Open the project in your editor of choice and run `starter/starter.ipynb`.

Make sure the Jupyter kernel points to the `venv` Python interpreter, not your
global Python install. In VS Code: click the kernel selector in the top-right of
the notebook and choose the interpreter at `venv/Scripts/python.exe`.

Run the cells in order, top to bottom. The full notebook (including
hyperparameter search) takes approximately **30–40 minutes** end to end on a
typical laptop CPU. The slowest steps are spaCy lemmatization (~2 min per fit)
and `RandomizedSearchCV` (~25 min for 24 model fits in cross-validation).

## Project Workflow

The notebook is organized into five phases:

1. **Data Exploration (EDA).** Inspect dataset shape, target distribution, column
   types, missing values, cardinality of categoricals, and length of text columns.
   Decisions on how to treat each column are documented inline as a summary.

2. **Building the Pipeline.** Construct separate preprocessing pipelines per
   feature type, combined via `ColumnTransformer`:
   - **Numerical** (`Age`, `Positive Feedback Count`): median imputation +
     standard scaling.
   - **Categorical** (`Division Name`, `Department Name`, `Class Name`):
     most-frequent imputation + one-hot encoding (with `handle_unknown='ignore'`
     for production safety).
   - **Text** (`Title` + `Review Text`, concatenated via a custom
     `TextConcatenator`): processed via two parallel branches —
     character-count features and spaCy-lemmatized TF-IDF.
   - **Excluded:** `Clothing ID` (531 unique values; redundant with
     `Department Name` and `Class Name`).

3. **Training.** Fit the full pipeline on the training set (90% of the data,
   16,597 reviews).

4. **Baseline evaluation.** Evaluate on the test set with multiple metrics
   (accuracy, precision, recall, F1 per class) and a confusion matrix.

5. **Fine-tuning.** Run `RandomizedSearchCV` (8 random combinations × 3-fold CV)
   optimizing **macro-F1** (chosen because the dataset is imbalanced 81.6% / 18.4%
   and accuracy alone would be misleading). Re-evaluate the tuned model on test.

## Custom Components

The pipeline includes three custom scikit-learn `Transformer` classes (in the
notebook):

- **`TextConcatenator`** — joins multiple text columns into a single string per
  row. Used to merge `Title` and `Review Text` before tokenization.
- **`CountCharacter`** — counts occurrences of a specific character in each
  text. Instantiated three times to produce features for spaces, exclamation
  marks, and question marks (signals of length and emphasis).
- **`SpacyLemmatizer`** — lemmatizes input text using a loaded spaCy pipeline.
  Filters out punctuation and whitespace tokens, returning lemmatized strings
  ready for TF-IDF vectorization.

Each custom transformer extends `BaseEstimator` and `TransformerMixin` and sets
`self.is_fitted_ = True` in `fit()` to comply with scikit-learn's stricter
fitted-state validation in version 1.4+.

## Results

| Metric                         | Baseline | Tuned  | Δ        |
|--------------------------------|----------|--------|----------|
| Accuracy                       | 0.876    | 0.876  | =        |
| Macro F1                       | 0.74     | 0.78   | +4 pp    |
| **Recall (class 0 — not rec.)**| **0.43** | **0.60** | **+17 pp** |
| Precision (class 0)            | 0.77     | 0.67   | -10 pp   |
| F1 (class 0)                   | 0.55     | 0.63   | +8 pp    |

The most impactful hyperparameter found was `class_weight='balanced'` on the
`RandomForestClassifier`, which compensates for the class imbalance during
training. The tuned model detects significantly more dissatisfied customers
(recall of class 0 jumps from 43% to 60%) at the cost of more false alarms.
For StyleSense's business goal — identifying unhappy customers to act on —
this trade-off is favorable: a missed dissatisfied customer is more costly
than a false alarm that a human reviewer can quickly dismiss.

## Built With

- [scikit-learn](https://scikit-learn.org/) — pipeline, preprocessing,
  RandomForestClassifier, RandomizedSearchCV.
- [spaCy](https://spacy.io/) — tokenization and lemmatization via the
  `en_core_web_sm` pretrained pipeline.
- [pandas](https://pandas.pydata.org/) — data loading and exploration.
- [Jupyter Notebook](https://jupyter.org/) — interactive development
  environment.

## License

See [LICENSE.txt](LICENSE.txt).