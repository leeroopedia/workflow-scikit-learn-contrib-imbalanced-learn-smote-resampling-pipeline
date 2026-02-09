# SMOTE Resampling Pipeline

> End-to-end imbalanced dataset resampling and classification using SMOTE variants within an imblearn Pipeline.

## Overview

### What is this?

A ready-to-use pipeline for training classifiers on datasets where one class has far fewer samples than another. It uses SMOTE (Synthetic Minority Over-sampling Technique) to generate synthetic training examples for the underrepresented class, then trains a classifier on the balanced data.

### Why use this?

When classes are imbalanced (e.g., 5% fraud vs 95% legitimate transactions), classifiers tend to ignore the minority class entirely and still achieve high accuracy. SMOTE addresses this by creating synthetic minority samples through interpolation between existing ones. Wrapping SMOTE in an imblearn Pipeline ensures that resampling happens only during training -- never during prediction or cross-validation scoring -- which prevents data leakage.

Without this workflow, you would need to manually resample your data before each training fold, carefully avoid leaking synthetic samples into validation sets, and wire up the sampler/classifier interaction yourself.

### When to use this?

Use this when your labeled dataset has significant class imbalance (minority class below 20-30% of samples) and you want to train a scikit-learn compatible classifier.

**Example use cases:**

- Fraud detection where fraudulent transactions represent <1% of data
- Medical diagnosis with rare disease classification
- Manufacturing defect detection with >95% non-defective samples
- Customer churn prediction with low churn rates

---

## Quick Start

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-scikit-learn-contrib-imbalanced-learn-smote-resampling-pipeline.git
cd workflow-scikit-learn-contrib-imbalanced-learn-smote-resampling-pipeline
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run the full pipeline with default settings (SMOTE + LinearSVC)
python scripts/run_pipeline.py

# Use a custom configuration
python scripts/run_pipeline.py --config config/experiments/borderline_smote.yaml

# Compare all SMOTE variants on the same dataset
python scripts/compare_samplers.py

# Run cross-validation
python scripts/cross_validate.py --cv 10 --scoring balanced_accuracy
```

---

## Project Structure

```
workflow-scikit-learn-contrib-imbalanced-learn-smote-resampling-pipeline/
├── README.md
├── requirements.txt
├── config/
│   ├── default.yaml                 # Default pipeline configuration
│   └── experiments/
│       └── borderline_smote.yaml    # BorderlineSMOTE experiment
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── preparation.py          # Dataset generation and splitting
│   ├── samplers/
│   │   ├── __init__.py
│   │   └── registry.py             # SMOTE variant registry
│   ├── pipeline/
│   │   ├── __init__.py
│   │   └── builder.py              # Pipeline assembly
│   ├── training/
│   │   ├── __init__.py
│   │   └── trainer.py              # Training and cross-validation
│   └── evaluation/
│       ├── __init__.py
│       └── metrics.py              # Balanced evaluation metrics
├── scripts/
│   ├── run_pipeline.py             # Main entry point
│   ├── compare_samplers.py         # Sampler comparison tool
│   └── cross_validate.py           # Cross-validation runner
├── tests/
│   └── test_pipeline.py            # Unit tests
└── .gitignore
```

**Why this structure?** The workflow maps directly onto an ML training pipeline: data preparation, sampler selection, pipeline construction, training, and evaluation. Each concern is isolated in its own module so that you can swap samplers, classifiers, or evaluation metrics independently without modifying other parts.

---

## Configuration

All parameters are controlled via YAML config files. The default config (`config/default.yaml`) provides working defaults; create new files in `config/experiments/` for different settings.

### Key Parameters

| Section | Parameter | Description | Default |
|---------|-----------|-------------|---------|
| `data.n_samples` | Total dataset size | Samples for synthetic data generation | `1000` |
| `data.weights` | Class proportions | List like `[0.1, 0.9]` for 10% minority | `[0.1, 0.9]` |
| `data.test_size` | Test fraction | Fraction reserved for evaluation | `0.2` |
| `sampler.type` | SMOTE variant | See sampler selection guide below | `smote` |
| `sampler.params.k_neighbors` | Nearest neighbors | Neighbors used for interpolation | `5` |
| `sampler.params.sampling_strategy` | Target ratio | `auto` equalizes classes | `auto` |
| `preprocessing.scale_features` | Feature scaling | Apply StandardScaler | `true` |
| `classifier.type` | Classifier | `linear_svc`, `logistic_regression`, `random_forest`, `knn` | `linear_svc` |
| `cross_validation.enabled` | Run CV | Enable k-fold cross-validation | `false` |
| `cross_validation.cv` | Folds | Number of CV folds | `5` |

### Sampler Selection Guide

| Sampler | Config Key | Best For |
|---------|-----------|----------|
| SMOTE | `smote` | General-purpose; numerical features |
| BorderlineSMOTE | `borderline_smote` | Generating samples near decision boundary |
| SVMSMOTE | `svm_smote` | Using SVM support vectors to guide generation |
| KMeansSMOTE | `kmeans_smote` | Cluster-aware synthetic generation |
| ADASYN | `adasyn` | Focusing on hard-to-classify samples |
| SMOTENC | `smotenc` | Mixed numerical + categorical features |
| SMOTEN | `smoten` | Purely categorical features |
| SMOTEENN | `smote_enn` | SMOTE + aggressive noise cleaning |
| SMOTETomek | `smote_tomek` | SMOTE + conservative noise cleaning |

---

## Detailed Usage

### Step-by-Step Guide

The pipeline follows five steps:

1. **Data Preparation** -- Generates a synthetic imbalanced dataset (or load your own) and splits into stratified train/test sets
2. **Sampler Selection** -- Picks the configured SMOTE variant from the registry
3. **Pipeline Construction** -- Assembles an imblearn Pipeline: `[Scaler] -> Sampler -> Classifier`
4. **Model Training** -- Fits the pipeline; the sampler resamples only during `fit()`, never during `predict()`
5. **Prediction & Evaluation** -- Predicts on held-out test data and reports balanced accuracy

### Using Your Own Data

Replace the `prepare_data()` call in `scripts/run_pipeline.py` with your own data loading:

```python
import numpy as np
from src.pipeline.builder import build_pipeline
from src.training.trainer import train_pipeline
from src.evaluation.metrics import evaluate_predictions

# Load your data
X_train, y_train = ...  # your training data
X_test, y_test = ...    # your test data

config = {
    "sampler": {"type": "smote", "params": {"random_state": 42}},
    "classifier": {"type": "logistic_regression", "params": {"max_iter": 1000}},
    "preprocessing": {"scale_features": True},
}

pipeline = build_pipeline(config)
pipeline = train_pipeline(pipeline, X_train, y_train)
y_pred = pipeline.predict(X_test)
results = evaluate_predictions(y_test, y_pred)
print(f"Balanced accuracy: {results['balanced_accuracy']:.4f}")
```

### Comparing Samplers

Run the comparison script to test all SMOTE variants on the same data:

```bash
python scripts/compare_samplers.py
```

Or compare specific samplers:

```bash
python scripts/compare_samplers.py --samplers smote borderline_smote smote_enn smote_tomek
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Adding a New Sampler

1. Add the import to `src/samplers/registry.py`
2. Register it in the `_SAMPLER_REGISTRY` dictionary
3. Add a config example in `config/experiments/`

### Adding a New Classifier

1. Add the import to `src/pipeline/builder.py`
2. Register it in the `_CLASSIFIER_REGISTRY` dictionary

---

## References

- [imbalanced-learn documentation](https://imbalanced-learn.org/stable/)
- [imbalanced-learn GitHub repository](https://github.com/scikit-learn-contrib/imbalanced-learn)
- [SMOTE paper: Chawla et al. (2002)](https://arxiv.org/abs/1106.1813)
- [scikit-learn Pipeline documentation](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html)

---

## License

This project is licensed under the MIT License.
