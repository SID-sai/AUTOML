# AutoML CLI

A command-line AutoML tool that takes any CSV file and a task type, then automatically preprocesses the data and benchmarks a curated set of scikit-learn (and XGBoost) models against it — no manual feature engineering or model selection required.

Built as a hands-on learning project to understand what tools like `GridSearchCV` and AutoML libraries are actually doing under the hood, by implementing the preprocessing, hyperparameter search, and evaluation loops by hand.

## What it does

Given any CSV where the **last column is the target** to predict, and a task type, the tool will:

1. **Preprocess automatically** — handles missing values (mean/median imputation for numeric columns, most-frequent for categorical), one-hot encodes categorical features, label-encodes the target for classification, splits into train/test, and scales everything with `StandardScaler`.
2. **Train and tune multiple models** — sweeps a range of hyperparameters per model (e.g. `max_depth` for trees, `C` for Logistic Regression, kernel + degree for SVMs) and keeps only the best-performing configuration for each.
3. **Report results** — prints the best hyperparameters and evaluation metrics for every model. For clustering, it also renders a side-by-side plot comparing how each algorithm grouped the data.

## Supported tasks and models

**Classification** (10 models): Logistic Regression, Decision Tree, Random Forest, SVC, Gradient Boosting, AdaBoost, Gaussian Naive Bayes, MLP, K-Neighbors, XGBoost
Metrics: Accuracy, Precision, Recall, F1

**Regression** (10 models): Linear Regression, Polynomial Regression, Decision Tree, Random Forest, SVR, Ridge, Lasso, ElasticNet, Gradient Boosting, XGBoost
Metrics: R², MSE, MAE, MAPE

**Clustering** (5 models): KMeans, Agglomerative Clustering, DBSCAN, Mean Shift, Gaussian Mixture Model
Metric: Silhouette Score, plus a visual comparison plot (PCA-reduced to 2D when the dataset has more than 2 features)

## Installation

```bash
git clone <your-repo-url>
cd <repo-folder>
pip install -r requirements.txt
```

## Usage

```bash
python automl.py <dataset.csv> <classification|regression|clustering>
```

Example:
```bash
python automl.py data.csv classification
```

**Requirements for your CSV:**
- The last column must be the target variable you want to predict (ignored for clustering)
- For `regression`, the target column must be numeric
- For `classification`, the target can be numeric or text labels (auto-encoded)

## Example output

```
Random Forest Classifier
  best n_estimators = 100
  Accuracy: 0.94
  Precision: 0.93
  Recall: 0.94
  F1 Score: 0.93
```

For clustering, a matplotlib window opens showing all 5 models' clusters side by side, each labeled with its silhouette score.

## Project structure

```
.
├── automl.py                  # CLI entry point - routes to the right model file based on task
├── datapreprocessing_v2.py       # Shared preprocessing pipeline (imputation, encoding, scaling)
├── classification_model.py    # Classification models + hyperparameter search
├── model_regression.py        # Regression models + hyperparameter search
└── clustering_models.py       # Clustering models + hyperparameter search + comparison plot
```

## Notes / known limitations

- Hyperparameter search is a hand-rolled grid sweep (not `GridSearchCV`), by design — the point of this project was to understand the mechanics of tuning, not just call a library function.
- MNAR (missing-not-at-random) missingness isn't detected — the tool assumes missing values can be reasonably imputed with mean/median/most-frequent. For datasets where *why* something is missing matters, review the imputation strategy manually.
- Clustering visualizations use PCA to compress high-dimensional data down to 2D for plotting — this is a visual approximation only. Trust the silhouette score over the plot for actual model comparison.

## License

MIT
