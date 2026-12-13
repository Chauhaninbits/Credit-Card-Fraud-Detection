# Credit Card Fraud Detection

How much data do different sampling strategies keep when fraud accounts for just **0.17%** of transactions? This Python notebook explores that trade-off and compares a random forest, a decision tree and k-nearest neighbours on the same transformed features.

[Open the notebook](./crdit%20card%20fraud%20detection.ipynb) · [Get the dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

## What the experiment shows

The saved run starts with 283,726 rows after duplicate removal. Two methods produce an even class split, but they leave very different amounts of data for training.

| Sampling method | Rows after sampling | Fraud share | Used for model comparison |
| --- | ---: | ---: | --- |
| SMOTE | 566,506 | 50% | No |
| NearMiss | 946 | 50% | No |
| Random oversampling followed by random undersampling | 318,658 | 44.44% | Yes |

The notebook plots transaction amounts and correlations, checks missing values and outliers, and renames `Class` to `target`. It compares PCA and truncated SVD using five components each, then uses the representation with the higher total explained variance for all three classifiers.

## Run locally

Use Python 3 with a virtual environment. The commands below are for macOS or Linux.

```bash
git clone https://github.com/Chauhaninbits/Credit-Card-Fraud-Detection.git
cd Credit-Card-Fraud-Detection
python3 -m venv .venv
source .venv/bin/activate
python -m pip install jupyterlab pandas numpy matplotlib seaborn scipy scikit-learn imbalanced-learn
jupyter lab
```

1. Download and extract `creditcard.csv` from the linked dataset. It is not bundled with this repository. The expected columns are `Time`, `V1` through `V28`, `Amount` and `Class`. A label of 1 indicates fraud.
2. Place the CSV beside the notebook. In the loading cell, replace `/content/creditcard.csv` with `creditcard.csv`. In Colab, uploading the CSV to `/content` lets you keep the original path.
3. Run all cells in order. Check the class proportions before sampling, then compare the row counts above with your output. The final cell prints a three-row model comparison.

## Interpreting the scores

The saved output ranks the random forest first. Treat this as an exploratory result. Resampling before the train/test split can put copies of one transaction on both sides. Fitting dimensionality reduction before the split also exposes the transformation to the test data.

The column labelled **AUPRC score** uses `average_precision_score` with predicted class labels. Those labels give only one operating point and cannot show how precision changes across score thresholds.

For a stronger evaluation, split the original data first, fit sampling and dimensionality reduction within training folds, then compute average precision from positive-class probabilities on an untouched test set. Report precision and recall at a chosen review threshold. Set random states for the split, samplers and stochastic models to make runs comparable.
