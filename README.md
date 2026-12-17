# UQBench
### A Python Toolbox for Uncertainty Quantification in Machine Learning Classification

<p align="center">
  <strong>Beyond Accuracy: Understanding Prediction Confidence, Uncertainty, and Reliability.</strong>
</p>

<p align="center">
  <a href="https://github.com/chandrabhuma/UQBench">
    <img src="https://img.shields.io/badge/Project-UQBench-2563EB?style=for-the-badge" alt="UQBench">
  </a>
  <img src="https://img.shields.io/badge/Version-0.2.0-blue?style=for-the-badge" alt="Version 0.2.0">
  <img src="https://img.shields.io/badge/Python-3.9%2B-blue?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="MIT License">
</p>

<p align="center">
  <a href="https://github.com/chandrabhuma/UQBench/stargazers">
    <img src="https://img.shields.io/github/stars/chandrabhuma/UQBench?style=social" alt="GitHub stars">
  </a>
  <a href="https://github.com/chandrabhuma/UQBench/network/members">
    <img src="https://img.shields.io/github/forks/chandrabhuma/UQBench?style=social" alt="GitHub forks">
  </a>
</p>

---

## ◈ Overview

**UQBench** is an open-source Python toolbox for evaluating predictive uncertainty, confidence, probability calibration, and probabilistic scoring in machine learning classification models.

Traditional classification evaluation primarily focuses on predictive accuracy. However, a reliable machine learning model should also provide meaningful confidence estimates and well-calibrated class probabilities.

UQBench addresses this need through a unified interface for analyzing class-probability predictions from different machine learning classifiers. It helps researchers investigate not only *what a model predicts*, but also *how confident and reliable those predictions are*.

The toolbox supports both labelled and unlabelled probability predictions, providing sample-level uncertainty measurements, aggregate evaluation metrics, and diagnostic visualizations.

**Current release:** `v0.2.0`

---

## ✦ Key Features

| Capability | Description |
|:---|:---|
| Predictive Uncertainty | Quantifies uncertainty in class-probability distributions. |
| Confidence Analysis | Evaluates prediction confidence and class separation. |
| Probabilistic Scoring | Measures the quality of predicted class probabilities using ground-truth labels. |
| Calibration Analysis | Evaluates agreement between predicted confidence and observed accuracy. |
| Diagnostic Visualization | Generates reliability, confidence, and uncertainty plots. |
| Label-Free Evaluation | Calculates predictive uncertainty without requiring ground-truth labels. |

---

## ◈ Implemented Metrics

### 1. Predictive Uncertainty

| Metric | Description |
|:---|:---|
| Predictive Entropy | Measures uncertainty in the predicted probability distribution. |
| Normalized Entropy | Normalizes predictive entropy by the maximum possible entropy. |
| Variation Ratio | Measures predictive uncertainty as one minus the maximum class probability. |
| Gini Uncertainty | Measures probability dispersion across the predicted classes. |

### 2. Prediction Confidence

| Metric | Description |
|:---|:---|
| Maximum Probability | Highest predicted class probability. |
| Prediction Margin | Difference between the highest and second-highest class probabilities. |

### 3. Probabilistic Scoring

*These metrics require ground-truth labels.*

| Metric | Description |
|:---|:---|
| Multiclass Brier Score | Measures squared error between predicted probabilities and one-hot ground-truth labels. |
| Negative Log-Likelihood (NLL) | Measures the negative logarithm of the probability assigned to the true class. |

### 4. Probability Calibration

*These metrics require ground-truth labels.*

| Metric | Description |
|:---|:---|
| Expected Calibration Error (ECE) | Measures the weighted average calibration gap across confidence bins. |
| Maximum Calibration Error (MCE) | Measures the largest calibration gap among non-empty confidence bins. |

**Calibration implementation:** The current release uses top-label calibration with equal-width confidence bins.

---

## ◈ Diagnostic Visualizations

UQBench provides three diagnostic visualizations to support the interpretation of classification uncertainty and reliability.

### Reliability Diagram

Evaluates the agreement between predicted confidence and observed classification accuracy. The diagonal represents perfect calibration.

```python
report.plot_reliability_diagram()
```

### Prediction Confidence Distribution

Visualizes the distribution of maximum predicted class probabilities across samples.

```python
report.plot_confidence_distribution()
```

### Uncertainty Distribution

Provides a comparative view of predictive entropy, normalized entropy, variation ratio, and Gini uncertainty.

```python
report.plot_uncertainty_distribution()
```

---

## ⚙ Installation

### Install directly from GitHub

```bash
pip install git+https://github.com/chandrabhuma/UQBench.git
```

### Alternatively, clone the repository

```bash
git clone https://github.com/chandrabhuma/UQBench.git
cd UQBench
pip install .
```

### Editable installation for development

```bash
pip install -e .
```

### Install development dependencies

```bash
pip install -e ".[dev]"
```

---

## ⇨ Quick Start

### 1. Import the toolbox

```python
import numpy as np
from uqbench import classification_report
```

### 2. Prepare class-probability predictions

UQBench accepts a two-dimensional probability matrix in which rows represent samples and columns represent classes.

```python
probabilities = np.array([
    [0.90, 0.05, 0.05],
    [0.10, 0.80, 0.10],
    [0.20, 0.30, 0.50],
    [0.70, 0.20, 0.10]
])

y_true = np.array([0, 1, 2, 1])

class_names = [
    "Class A",
    "Class B",
    "Class C"
]
```

### 3. Generate the classification report

```python
report = classification_report(
    probabilities=probabilities,
    y_true=y_true,
    class_names=class_names
)

report.summary()
```

The report provides predictive uncertainty, confidence, probabilistic scoring, and calibration metrics.

### 4. Retrieve sample-level results

```python
sample_results = report.sample_results()

print(sample_results)
```

Returns sample-level predictions and their corresponding uncertainty and confidence measurements.

### 5. Retrieve calibration results

```python
calibration_results = report.calibration_results()

print(calibration_results)
```

Returns the confidence-bin statistics used for calibration analysis.

---

## ◈ Evaluation Without Ground-Truth Labels

UQBench can evaluate predictive uncertainty and confidence using only a class-probability matrix.

This is useful when model predictions are available but reference labels are not.

```python
report = classification_report(
    probabilities=probabilities
)

report.summary()

report.plot_confidence_distribution()
report.plot_uncertainty_distribution()
```

The following metrics require ground-truth labels and are therefore unavailable in the unlabelled setting:

- Accuracy
- Multiclass Brier Score
- Negative Log-Likelihood
- Expected Calibration Error
- Maximum Calibration Error

The reliability diagram also requires ground-truth labels.

---

## ◈ Input Requirements

### Probability matrix

The input probability matrix must satisfy:

- A two-dimensional array of shape `(n_samples, n_classes)`.
- Each row represents one sample.
- Each column represents one class.
- All probability values must be finite and lie between 0 and 1.
- Each row must sum to 1.

### Ground-truth labels

When supplied:

- Labels must be a one-dimensional array.
- Labels must contain integer class indices.
- The indices must correspond to the columns of the probability matrix.
- The number of labels must match the number of samples.

---

## ◈ Running the Example

A complete runnable example is available in:

```text
examples/basic_classification.py
```

Execute it from the repository root:

```bash
python examples/basic_classification.py
```

The example demonstrates:

- Classification report generation.
- Sample-level uncertainty analysis.
- Probability calibration analysis.
- Reliability diagram generation.
- Confidence and uncertainty visualizations.

---

## ◈ Automated Testing

UQBench uses `pytest` for automated testing.

Execute the complete test suite:

```bash
pytest -v tests/
```

**Current testing status:** 44 automated tests passed during development of version 0.1.0.

---

## ◈ Project Architecture

```text
UQBench/
│
├── uqbench/
│   ├── __init__.py
│   ├── classification.py
│   ├── validation.py
│   │
│   ├── metrics/
│   │   ├── __init__.py
│   │   ├── entropy.py
│   │   ├── confidence.py
│   │   ├── scoring.py
│   │   └── calibration.py
│   │
│   └── plots/
│       ├── __init__.py
│       └── classification_plots.py
│
├── tests/
│   ├── test_calibration.py
│   ├── test_classification.py
│   ├── test_confidence.py
│   ├── test_entropy.py
│   ├── test_plots.py
│   └── test_scoring.py
│
├── examples/
│   └── basic_classification.py
│
├── README.md
├── LICENSE
├── .gitignore
└── pyproject.toml
```

---

## ◈ Development Roadmap

The following capabilities are planned for future releases:

| Area | Planned Development |
|:---|:---|
| Uncertainty Estimation | Additional predictive uncertainty estimation methods. |
| Calibration | Advanced calibration methods and reliability analysis. |
| Conformal Prediction | Prediction sets and coverage-based uncertainty evaluation. |
| Ensemble Methods | Ensemble-based uncertainty estimation and disagreement analysis. |
| Regression | Regression uncertainty quantification. |
| Visualization | Additional diagnostic plots and comparative analysis. |
| Applications | Real-world machine learning evaluation examples. |

---

## ◈ Contributing

Contributions, suggestions, bug reports, and feature requests are welcome.

Researchers and developers working on uncertainty quantification, probabilistic machine learning, and reliable artificial intelligence are encouraged to contribute.

---

## ◈ License

UQBench is distributed under the **MIT License**.

See the [`LICENSE`](LICENSE) file for details.

---

## ◈ Repository

<p align="center">
  <a href="https://github.com/chandrabhuma/UQBench">
    <img src="https://img.shields.io/badge/GitHub-Explore%20UQBench-181717?style=for-the-badge&logo=github" alt="Explore UQBench on GitHub">
  </a>
</p>

**GitHub:** https://github.com/chandrabhuma/UQBench

<p align="center">
  <strong>UQBench — Towards More Reliable and Trustworthy Machine Learning.</strong>
</p>

---

## ◈ Exporting Results

UQBench provides an `export_results()` method to export classification
analysis results into CSV files and diagnostic plots in PNG or PDF format.

### Basic Usage

```python
exported_files = report.export_results(
    output_dir="UQBench_Results",
    formats=["csv", "png", "pdf"]
)
```

### Supported Export Formats

| Format | Exported Content |
|:---|:---|
| CSV | Sample-level results, uncertainty metrics, summary metrics, and calibration results when labels are available. |
| PNG | Confidence distribution, uncertainty distribution, and reliability diagram when labels are available. |
| PDF | Diagnostic plots in PDF format. |

### Output Structure

```text
UQBench_Results/
    CSV/
        sample_results.csv
        uncertainty_metrics.csv
        summary_metrics.csv
        calibration_results.csv
    Plots/
        confidence_distribution.png
        uncertainty_distribution.png
        reliability_diagram.png
```

Calibration results and reliability diagrams are generated only when
ground-truth labels are provided.

You can also select individual formats:

```python
report.export_results(output_dir="My_Results", formats=["csv"])
```

The method returns a dictionary containing the paths of the exported files.
