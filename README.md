
# UQBench

### A Python Toolbox for Uncertainty Quantification in Machine Learning Classification

UQBench is an open-source Python toolbox designed to evaluate predictive uncertainty, confidence, probability calibration, and scoring metrics in machine learning classification models.

It provides a unified interface for analyzing class-probability predictions from different machine learning classifiers, helping researchers understand not only what a model predicts, but also how confident and reliable its predictions are.

**Current version:** 0.1.0 (Alpha)

---

## Features

### 1. Predictive Uncertainty Metrics

| Metric | Description |
|---|---|
| Predictive Entropy | Measures uncertainty in the predicted probability distribution. |
| Normalized Entropy | Entropy normalized by the maximum possible entropy. |
| Variation Ratio | Measures predictive uncertainty using one minus the maximum class probability. |
| Gini Uncertainty | Measures probability dispersion across classes. |

### 2. Confidence Metrics

| Metric | Description |
|---|---|
| Maximum Probability | Highest predicted class probability. |
| Prediction Margin | Difference between the highest and second-highest probabilities. |

### 3. Scoring Metrics

These metrics require ground-truth labels.

| Metric | Description |
|---|---|
| Multiclass Brier Score | Measures the squared error between predicted probabilities and one-hot labels. |
| Negative Log-Likelihood (NLL) | Measures the negative log probability assigned to the true class. |

### 4. Probability Calibration Metrics

| Metric | Description |
|---|---|
| Expected Calibration Error (ECE) | Measures the weighted average difference between confidence and accuracy across bins. |
| Maximum Calibration Error (MCE) | Measures the maximum calibration gap across non-empty bins. |

The current implementation uses top-label calibration with equal-width confidence bins.

### 5. Diagnostic Visualizations

UQBench provides three visualizations:

- Reliability Diagram
- Prediction Confidence Distribution
- Uncertainty Distribution

---

## Installation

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

For development, use editable installation:

```bash
pip install -e .
```

To install development dependencies:

```bash
pip install -e ".[dev]"
```

---

## Quick Start

### 1. Import UQBench

```python
import numpy as np
from uqbench import classification_report
```

### 2. Prepare prediction probabilities

UQBench accepts a two-dimensional probability matrix.

Each row represents a sample, and each column represents a class.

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

### 3. Generate a classification report

```python
report = classification_report(
    probabilities,
    y_true,
    class_names=class_names
)

report.summary()
```

The summary provides predictive uncertainty, confidence, supervised scoring, and probability calibration metrics.

### 4. Retrieve sample-level results

```python
sample_results = report.sample_results()
print(sample_results)
```

This returns sample-level predictions and their corresponding uncertainty and confidence measurements.

### 5. Retrieve calibration results

```python
calibration = report.calibration_results()
print(calibration)
```

---

## Visualization Examples

### Reliability Diagram

```python
report.plot_reliability_diagram()
```

### Prediction Confidence Distribution

```python
report.plot_confidence_distribution()
```

### Uncertainty Distribution

```python
report.plot_uncertainty_distribution()
```

---

## Using UQBench Without Ground-Truth Labels

UQBench can calculate predictive uncertainty and confidence metrics using only a probability matrix.

```python
report = classification_report(probabilities)

report.summary()

report.plot_confidence_distribution()
report.plot_uncertainty_distribution()
```

However, ground-truth labels are necessary for supervised scoring and calibration metrics, including:

- Accuracy
- Multiclass Brier Score
- Negative Log-Likelihood
- Expected Calibration Error
- Maximum Calibration Error

A reliability diagram also requires ground-truth labels.

---

## Input Requirements

The probability matrix must satisfy the following conditions:

- Must be a two-dimensional array.
- Each row must represent one sample.
- Each column must represent one class.
- Probability values must be finite and between 0 and 1.
- Each probability row must sum to 1.

When ground-truth labels are supplied:

- Labels must be a one-dimensional array.
- Labels must contain integer class indices.
- The indices must correspond to the columns of the probability matrix.

---

## Example

A complete runnable example is available in:

```text
examples/basic_classification.py
```

Execute it from the repository root:

```bash
python examples/basic_classification.py
```

The example demonstrates report generation, sample-level results, calibration analysis, and all three visualizations.

---

## Project Structure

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

## Testing

UQBench uses pytest for automated testing.

Run the complete test suite:

```bash
pytest -v tests/
```

The current development version includes **44 automated tests, all passing**.

---

## Development Roadmap

Planned development includes:

- Additional uncertainty estimation methods.
- Advanced calibration and reliability analysis.
- Conformal prediction methods.
- Ensemble-based uncertainty estimation.
- Regression uncertainty quantification.
- Additional diagnostic visualizations.
- Real-world machine learning application examples.

---

## Contributing

Contributions, suggestions, bug reports, and feature requests are welcome.

Researchers and developers interested in uncertainty quantification and reliable machine learning are encouraged to contribute.

---

## License

UQBench is distributed under the MIT License.

See the `LICENSE` file for details.

---

## Repository

GitHub: https://github.com/chandrabhuma/UQBench
