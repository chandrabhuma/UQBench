# UQBench
### A Python Toolbox for Uncertainty Quantification in Machine Learning

<p align="center">
  <img src="https://github.com/chandrabhuma/UQBench/blob/main/uqbench/UQbench-banner.png" alt="UQBench – Uncertainty Quantification for Machine Learning" width="100%">
</p>

<p align="center">
  <strong>Evaluate. Understand. Quantify.</strong>
</p>

<p align="center">
  <a href="https://github.com/chandrabhuma/UQBench">
    <img src="https://img.shields.io/badge/version-0.5.0-blue.svg" alt="Version 0.5.0">
  </a>
  <a href="https://github.com/chandrabhuma/UQBench/blob/main/LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License">
  </a>
  <img src="https://img.shields.io/badge/tests-170%20passed-brightgreen.svg" alt="170 Tests Passed">
  <img src="https://img.shields.io/badge/status-active%20development-orange.svg" alt="Active Development">
</p>

---
<p align="center">
  <img src="https://github.com/chandrabhuma/UQBench/blob/main/bec_logo.jpg"
       alt="College Logo"
       width="130">
</p>
<p align="center">
  <strong>Developed by</strong><br>
  <strong>Dr. B. Chandra Mohan</strong><br>
  Professor, Department of Electronics and Communication Engineering<br>
  Bapatla Engineering College, Bapatla-522102
</p>

## 🔍 Overview

**UQBench** is an open-source Python toolbox designed to help researchers and machine learning practitioners evaluate and understand predictive uncertainty in classification models.

Traditional machine learning evaluation focuses primarily on predictive accuracy. However, a model's confidence in its predictions is equally important, particularly in applications where reliability and trustworthy predictions matter.

UQBench provides a collection of uncertainty metrics, calibration evaluation methods, and visualization tools to analyze the confidence and reliability of classification models.

The toolbox is designed to work with predicted class probabilities from different machine learning and deep learning classifiers.

## ⚙️ Key Features

- **Uncertainty Metrics:** Quantify predictive uncertainty using multiple probability-based measures.
- **Classification Evaluation:** Evaluate model performance using accuracy, Brier score, and negative log-likelihood.
- **Calibration Analysis:** Evaluate calibration using fixed-bin, adaptive, classwise, and RMS calibration errors.
- **Selective Prediction:** Evaluate confidence-based sample acceptance, coverage, selective risk, and risk–coverage trade-offs.
- **Conformal Prediction:** Evaluate prediction sets using empirical coverage, average set size, singleton rate, empty-set rate, and class-wise coverage.
- **Reliability Visualization:** Generate reliability diagrams and other diagnostic plots.
- **Result Export:** Export evaluation results as CSV, PNG, and PDF files.
- **Model Independent:** Use probability outputs from different classification algorithms.
## 📊 Implemented Metrics and Methods

### 1. Predictive Uncertainty Metrics

UQBench currently implements the following uncertainty measures:

| Metric | Description |
|---|---|
| Predictive Entropy | Measures the overall uncertainty in the predicted class probability distribution. |
| Normalized Entropy | Represents predictive entropy normalized by the maximum possible entropy. |
| Maximum Probability | Measures the confidence associated with the most probable class. |
| Prediction Margin | Measures the difference between the highest and second-highest class probabilities. |
| Variation Ratio | Measures the degree of disagreement with the most frequently predicted class. |
| Gini Uncertainty | Measures uncertainty based on the concentration of class probabilities. |

### 2. Classification Performance Metrics

When ground-truth labels are provided, UQBench supports:

- Accuracy
- Multiclass Brier Score
- Negative Log-Likelihood (NLL)

### 3. Calibration Evaluation

UQBench provides calibration-related evaluation methods:

- Expected Calibration Error (ECE)
- Maximum Calibration Error (MCE)
- Adaptive Expected Calibration Error (Adaptive ECE)
- Classwise Expected Calibration Error
- Root Mean Square Calibration Error (RMSCE)
- Thresholded Adaptive Calibration Error (TACE)
- Calibration Table
- Reliability Diagram
- Adaptive Reliability Diagram
- Classwise Calibration Visualization

**Thresholded Adaptive Calibration Error (TACE)** uses a class-wise one-vs-rest approach. It excludes class probabilities below a specified threshold, divides the retained probabilities into approximately equal-frequency bins, and averages the calibration gaps across bins and classes. The default threshold is 0.01 and the default number of bins is 15.

These methods help investigate whether a classifier's predicted confidence corresponds to its actual predictive performance.

### 4. Selective Prediction Evaluation

UQBench supports confidence-based selective prediction, allowing a classifier to abstain from predictions when its confidence is below a specified threshold.

Implemented methods include:

- **Coverage:** Fraction of samples accepted for prediction.
- **Selective Risk:** Classification error rate among accepted samples.
- **Risk–Coverage Curve:** Illustrates how prediction risk changes as the accepted sample coverage varies.
- **Area Under the Risk–Coverage Curve (AURC):** Summarizes the risk–coverage trade-off using trapezoidal integration.
- **Excess AURC (E-AURC):** Measures the difference between the model's AURC and the optimal AURC obtained by ranking correctly classified samples before incorrectly classified samples. Lower values indicate better confidence ranking; zero indicates optimal ranking under the implemented integration convention.

Samples are accepted when their maximum predicted class probability is greater than or equal to the selected confidence threshold. Samples with tied confidence values are accepted together when constructing the risk–coverage curve.

### 5. Conformal Prediction Evaluation

UQBench evaluates externally generated conformal prediction sets without requiring users to implement a particular conformal prediction algorithm.

| Metric | Description |
|---|---|
| Empirical Coverage | Fraction of samples whose true class is included in their prediction set. |
| Average Set Size | Average number of classes included in each prediction set. |
| Singleton Rate | Fraction of prediction sets containing exactly one class. |
| Empty Set Rate | Fraction of prediction sets containing no classes. |
| Class-wise Coverage | Empirical coverage calculated separately for each ground-truth class. |

Two diagnostic visualizations are available: Prediction Set Size Distribution and Class-wise Coverage.

Prediction sets are represented by a Boolean matrix of shape `(n_samples, n_classes)`, where `True` indicates that a class is included in the prediction set.

## 📦 Installation

Clone the repository:

```bash
git clone https://github.com/chandrabhuma/UQBench.git
```

Navigate to the project directory:

```bash
cd UQBench
```

Install the package in editable mode:

```bash
pip install -e .
```
### ☁️ Google Colab Installation

```python
!git clone https://github.com/chandrabhuma/UQBench.git
%cd UQBench
!pip install -e .
```

## 📚 Documentation

Explore the following resources to understand and use UQBench effectively:

| Document | Description |
|---|---|
| 📘 [UQBench FAQ](https://github.com/chandrabhuma/UQBench/blob/main/UQBench_FAQ.pdf) | Answers to frequently asked questions about installation, usage, metrics, and interpretation. |
| 📊 [UQ Metrics Guide](https://github.com/chandrabhuma/UQBench/blob/main/UQBench_UQ_Metrics_Guide.pdf) | Practical guide explaining uncertainty metrics, their ranges, ideal values, and interpretation. |


## 🚀 Quick Start

The following example illustrates the basic workflow using predicted class probabilities.

```python
import numpy as np
from uqbench import classification_report

# Example predicted probabilities
y_prob = np.array([
    [0.85, 0.10, 0.05],
    [0.20, 0.70, 0.10],
    [0.10, 0.15, 0.75],
    [0.60, 0.30, 0.10],
    [0.15, 0.80, 0.05]
])

# Ground-truth labels
y_true = np.array([0, 1, 2, 0, 1])

# Generate classification uncertainty report
report = classification_report(
    y_prob,
    y_true
)

# Display the report
print(report)
```

The example demonstrates how to provide class probabilities and corresponding ground-truth labels to generate an uncertainty evaluation report.

### 🎯 Selective Prediction Example

Selective prediction allows the classifier to abstain from predictions when its confidence is below a specified threshold.

```python
# Evaluate selective prediction at a confidence threshold of 0.7
selective_results = report.selective_prediction_results(threshold=0.7)
print(selective_results)

# Calculate the risk–coverage curve and AURC
risk_coverage = report.risk_coverage_results()
print(risk_coverage)
print("AURC:", report.aurc)
print("E-AURC:", report.eaurc)

# Visualize the risk–coverage trade-off
report.plot_risk_coverage_curve()
```

### 🛡️ Conformal Prediction Evaluation Example

The following example illustrates evaluation of externally generated prediction sets. The sets are illustrative; in practice, they should be generated by a conformal prediction method.

```python
prediction_sets = np.array([
    [True,  False, False],
    [True,  True,  False],
    [False, True,  True ],
    [True,  False, False],
    [False, True,  False]
], dtype=bool)

conformal_results = report.conformal_prediction_results(prediction_sets)
print(conformal_results)

report.plot_prediction_set_size_distribution()
report.plot_classwise_coverage()
```

### 🧮 Standalone Metric Usage

The calibration and selective prediction metrics can also be imported independently:

```python
from uqbench import (
    thresholded_adaptive_calibration_error,
    excess_area_under_risk_coverage_curve
)

tace_result = thresholded_adaptive_calibration_error(
    y_prob, y_true
)

eaurc_result = excess_area_under_risk_coverage_curve(
    y_prob, y_true
)

print("TACE:", tace_result["TACE"])
print("E-AURC:", eaurc_result)
```

## 📤 Exporting Results

UQBench supports exporting evaluation results into multiple formats for further analysis and reporting.

```python
report.export_results(
    output_dir="UQBench_Results",
    formats=("csv", "png", "pdf")
)
```

The exported results include:

| Output File | Description |
|---|---|
| `sample_results.csv` | Sample-level prediction results. |
| `uncertainty_metrics.csv` | Sample-level uncertainty metric values. |
| `summary_metrics.csv` | Summary of evaluation metrics. |
| `calibration_results.csv` | Fixed-bin calibration results. |
| `adaptive_calibration_results.csv` | Adaptive calibration results. |
| `classwise_calibration_results.csv` | Classwise calibration results. |
| `risk_coverage_results.csv` | Risk–coverage values and AURC when ground-truth labels are available. |
| `conformal_prediction_results.csv` | Sample-level conformal prediction sets, set sizes, and coverage indicators (when conformal evaluation is performed). |
| `conformal_set_size_distribution.png` / `.pdf` | Prediction-set size distribution (when conformal evaluation is performed). |
| `conformal_classwise_coverage.png` / `.pdf` | Class-wise empirical coverage visualization (when conformal evaluation is performed). |
| Confidence Distribution | Visualization of prediction confidence. |
| Uncertainty Distribution | Visualization of predictive uncertainty. |
| Reliability Diagram | Fixed-bin calibration visualization. |
| Adaptive Reliability Diagram | Adaptive calibration visualization. |
| Classwise Calibration Plot | Classwise calibration visualization. |
| `risk_coverage_curve.png` / `risk_coverage_curve.pdf` | Risk–coverage curve visualizations. |

## 🌐 Applications

UQBench can be useful in a range of machine learning research applications, including:

- Medical image classification
- Remote sensing and satellite image analysis
- Industrial inspection and defect classification
- Scientific image classification
- Deep learning model evaluation
- Trustworthy and reliable artificial intelligence

## 🗺️ Roadmap

UQBench is under active development. Planned extensions include:

| Version | Planned Features |
|---|---|
| v0.3.0 | Advanced calibration evaluation and selective prediction |
| v0.4.0 | TACE, E-AURC, classification report improvements, and public metric exports |
| v0.5.0 | Conformal prediction evaluation, visualization, and result export integration |
| Future releases | Regression uncertainty and distribution-shift evaluation |

UQBench v0.5.0 introduces conformal prediction evaluation, including prediction-set metrics, class-wise coverage, diagnostic visualizations, and integration with result exports.

## 🧪 Testing and Validation

The current implementation has been validated using automated unit tests.

- **v0.2.0:** 48 automated tests passed.
- **v0.3.0:** 112 automated tests passed.
- **v0.4.0:** 129 automated tests passed.
- **v0.5.0:** 170 automated tests passed, including conformal prediction evaluation, visualization, export integration, and class-name validation.
- Package build verified for source distribution and wheel.
- Distribution metadata checked using `twine check`.

## 🗂️ Repository Structure

```text
UQBench/
│
├── uqbench/
│   ├── __init__.py
│   └── classification.py
│
├── tests/
│   └── test_export.py
│
├── docs/
│   └── images/
│       └── uqbench-banner.png
│
├── README.md
├── pyproject.toml
└── LICENSE
```

## 🤝 Contributing

Contributions, suggestions, and feedback are welcome.

Researchers and developers interested in uncertainty quantification, model calibration, and trustworthy machine learning are encouraged to contribute to the project.

You can contribute by:

- Suggesting additional uncertainty metrics.
- Reporting bugs or issues.
- Improving documentation.
- Contributing new evaluation methods.
- Sharing research applications using UQBench.

Please use the GitHub Issues section to report problems or suggest improvements.

## 📚 References

1. Shannon, C. E. (1948). A Mathematical Theory of Communication. *Bell System Technical Journal*.

2. Brier, G. W. (1950). Verification of Forecasts Expressed in Terms of Probability. *Monthly Weather Review*.

3. Guo, C., et al. (2017). On Calibration of Modern Neural Networks. *Proceedings of ICML*.

4. Naeini, M. P., Cooper, G. F., and Hauskrecht, M. (2015). Obtaining Well Calibrated Probabilities Using Bayesian Binning. *AAAI*.

5. Geifman, Y., and El-Yaniv, R. (2017). Selective Classification for Deep Neural Networks. *NeurIPS Workshop*.

6. Angelopoulos, A. N., and Bates, S. (2023). A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification. *Foundations and Trends in Machine Learning*.


## 📚 Citation

If you use UQBench in your research, please cite the repository:

```text
Chandra Mohan Bhuma. UQBench: A Python Toolbox for Uncertainty
Quantification in Machine Learning.
GitHub repository:
https://github.com/chandrabhuma/UQBench
```

A formal citation file and DOI will be added in a future release.

## ⚖️ License

UQBench is released under the **MIT License**. See the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgements

UQBench is developed to support the machine learning research community by providing accessible tools for uncertainty quantification and evaluation. I would like to thank the Faculty of ECE Dept, Principal Dr.Nazeer Shaik  and Management of Bapatla Engineering College, Bapatla for their constant support. 

---

<p align="center">
  <strong>UQBench — Making Machine Learning Uncertainty Measurable.</strong>
</p>

<p align="center">
  <a href="https://github.com/chandrabhuma/UQBench">GitHub Repository</a>
</p>
