# Eatery Customer Rating Prediction | MLP Assignment 3

A multiclass machine learning project that predicts customer ratings (1–5) for eatery reviews using review text, sentiment signals, and restaurant-related metadata.

<p align="center">
  <img src="https://img.shields.io/badge/Task-Multiclass%20Classification-blue" />
  <img src="https://img.shields.io/badge/Metric-Accuracy-orange" />
  <img src="https://img.shields.io/badge/Kaggle%20Score-0.7137-success" />
  <img src="https://img.shields.io/badge/Assignment%20Marks-70%2F100-brightgreen" />
</p>

## Kaggle Performance

| Result | Score |
|---|---:|
| Kaggle score | **0.7137** |
| Assignment marks | **70/100** |
| Task | Five-class rating prediction |
| Evaluation metric | Accuracy |

## Demo Video

[Watch the project walkthrough](https://youtu.be/I2xKhUa5ry4)

> Replace the placeholder above with your recorded project demonstration video link.

## Problem Statement

The objective is to predict the rating given by a customer to an eatery based on the review text and available eatery information.

The target variable is `rating`, with five possible classes: **1, 2, 3, 4, and 5**. This is treated as a multiclass classification problem.

## Dataset Overview

The notebook works with the competition-provided training and test datasets.

| Dataset | Rows |
|---|---:|
| Training data | 26,500 |
| Test data | 7,000 |

Important features include:

- `store_name` – name of the eatery
- `category` – eatery category
- `store_address` – eatery location/address
- `latitude`, `longitude` – geographical coordinates
- `rating_count` – number of ratings/reviews
- `review_time` – relative time of the review
- `review` – customer review text
- `rating` – target rating (training data only)

The `id` column is used to identify rows in the submission and is excluded from model training. The `category` column had only one value in the provided training data, so it was not useful for distinguishing records.

## Workflow

### 1. Exploratory Data Analysis

- Inspected dataset dimensions, data types, and descriptive statistics.
- Analysed the distribution of the five rating classes.
- Checked missing values, duplicate rows, repeated review texts, and possible numerical outliers.
- Explored review length, rating count, review time, and location-related patterns.

### 2. Data Cleaning and Feature Engineering

- Normalised review text, whitespace, and encoding artifacts.
- Converted `rating_count` into a numerical feature and applied a log transformation.
- Created sentiment polarity and subjectivity features.
- Created review character-count and word-count features.
- Counted positive and negative words.
- Retained store name, store address, review time, and geographical information as contextual features.
- Imputed missing numerical and categorical values through preprocessing.

### 3. Text and Metadata Representation

The notebook combines text-based and structured features:

- **Word-level TF-IDF (1–3 grams):** captures individual terms and short phrases.
- **Character-level TF-IDF (2–6 grams):** helps capture spelling variations and informal review text.
- **Sentiment features:** polarity and subjectivity, with a fallback sentiment approach.
- **Structured metadata:** store details, review time, rating count, and location.

The executed notebook produced a combined sparse text representation with **169,082 features** and a structured feature matrix with **84 features** for the training split.

### 4. Model Training and Comparison

Seven classifier types were compared:

1. Multinomial Naive Bayes
2. Complement Naive Bayes
3. SGD Hinge Classifier
4. Linear Support Vector Classifier (Linear SVC)
5. SGD Logistic Classifier
6. Extra Trees Classifier
7. Decision Tree Classifier

The Linear SVC model achieved the best base-model validation accuracy in the notebook.

### 5. Hyperparameter Tuning

Three model families were tuned:

- Multinomial Naive Bayes
- Complement Naive Bayes
- SGD Classifier

The tuning experiments compared parameter settings using the held-out validation set and accuracy as the primary selection metric.

### 6. Validation and Exact-Review Matching

A stratified 80:20 train-validation split was used.

The selected Linear SVC classifier was evaluated using Accuracy, Macro-F1, Weighted-F1, and Quadratic Weighted Kappa. A conservative exact-review lookup was also tested: it only overrides a classifier prediction when an identical cleaned review has a unanimous rating in the training split.

| Validation approach | Accuracy |
|---|---:|
| Linear SVC classifier | 0.7147 |
| Linear SVC + unanimous exact-review lookup | **0.7164** |

These are local validation results, not the Kaggle leaderboard score.

### 7. Kaggle Submission

- Generated predictions for all 7,000 test rows.
- Used discrete integer rating labels from **1 to 5**.
- Applied exact-review matching only when all matching training labels agreed.
- Validated the submission format before export.

The final submission file is named `submission.csv` and contains exactly two columns: `id` and `rating`.

## Results

- **Kaggle score:** 0.7137
- **Assignment marks:** 70/100
- **Best base classifier on local validation:** Linear SVC
- **Local validation accuracy after exact-review lookup:** 0.7164

## Tech Stack

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- TF-IDF Vectorization
- Natural Language Processing (NLP)
- Text classification
- Feature engineering
- Jupyter Notebook / Kaggle Notebooks


You can rename the notebook to a cleaner filename such as `eatery_customer_rating_prediction.ipynb` before committing it, and update the structure above accordingly.

## How to Run

1. Clone this repository.
2. Open the notebook in Jupyter Notebook, JupyterLab, or Kaggle.
3. Add the competition's `train.csv`, `test.csv`, and `sample_submission.csv` files to the expected input directory.
4. Run the notebook cells in order.
5. The notebook generates `submission.csv` for Kaggle.

## Key Learnings

- Turning review text into numerical features using word- and character-level TF-IDF.
- Combining unstructured text with structured metadata.
- Comparing multiple multiclass classification algorithms.
- Using stratified validation and several complementary evaluation metrics.
- Applying conservative exact-match logic without overriding ambiguous repeated reviews.
- Preparing and validating a competition-ready Kaggle submission.

## Author

**Shrijal Gupta**  

---

If you find this project useful, feel free to star the repository.
