
import numpy as np
import pandas as pd

from uqbench.metrics.entropy import (
    predictive_entropy,
    normalized_entropy,
    _validate_probabilities
)

from uqbench.metrics.confidence import (
    maximum_probability,
    prediction_margin,
    variation_ratio,
    gini_uncertainty
)

from uqbench.metrics.scoring import (
    multiclass_brier_score,
    negative_log_likelihood,
    _validate_labels
)

from uqbench.metrics.calibration import calibration_errors


class ClassificationReport:

    def __init__(
        self, probabilities, y_true=None,
        class_names=None, n_bins=15
    ):

        self.probabilities = _validate_probabilities(probabilities)

        self.n_samples, self.n_classes = self.probabilities.shape

        if class_names is not None and len(class_names) != self.n_classes:
            raise ValueError("Number of class names must match number of classes.")

        self.class_names = class_names
        self.predictions = np.argmax(self.probabilities, axis=1)

        self.per_sample = pd.DataFrame({
            "predicted_class": self.predictions,
            "entropy": predictive_entropy(self.probabilities),
            "normalized_entropy": normalized_entropy(self.probabilities),
            "maximum_probability": maximum_probability(self.probabilities),
            "prediction_margin": prediction_margin(self.probabilities),
            "variation_ratio": variation_ratio(self.probabilities),
            "gini_uncertainty": gini_uncertainty(self.probabilities)
        })

        if class_names is not None:
            self.per_sample["predicted_label"] = [
                class_names[i] for i in self.predictions
            ]

        metric_columns = [
            "entropy", "normalized_entropy", "maximum_probability",
            "prediction_margin", "variation_ratio", "gini_uncertainty"
        ]

        self.metrics = pd.DataFrame({
            "Mean": self.per_sample[metric_columns].mean(),
            "Std": self.per_sample[metric_columns].std(),
            "Min": self.per_sample[metric_columns].min(),
            "Max": self.per_sample[metric_columns].max()
        })

        self.y_true = None
        self.performance_metrics = None
        self.calibration_metrics = None
        self.calibration_table = None

        if y_true is not None:

            self.y_true = _validate_labels(
                y_true, self.n_samples, self.n_classes
            )

            self.per_sample["true_class"] = self.y_true
            self.per_sample["correct"] = (
                self.predictions == self.y_true
            )

            self.per_sample["true_class_probability"] = (
                self.probabilities[
                    np.arange(self.n_samples), self.y_true
                ]
            )

            if class_names is not None:
                self.per_sample["true_label"] = [
                    class_names[i] for i in self.y_true
                ]

            self.performance_metrics = pd.Series({
                "Accuracy": np.mean(self.predictions == self.y_true),
                "Multiclass Brier Score": multiclass_brier_score(
                    self.probabilities, self.y_true
                ),
                "Negative Log-Likelihood": negative_log_likelihood(
                    self.probabilities, self.y_true
                )
            }, name="Value")

            calibration = calibration_errors(
                self.probabilities,
                self.y_true,
                n_bins=n_bins
            )

            self.calibration_metrics = pd.Series({
                "Expected Calibration Error": calibration["ECE"],
                "Maximum Calibration Error": calibration["MCE"]
            }, name="Value")

            self.calibration_table = pd.DataFrame(
                calibration["bin_results"]
            )

    def summary(self):

        print("\nUQBench - Classification Report")
        print("=" * 65)

        print(f"Number of samples : {self.n_samples}")
        print(f"Number of classes : {self.n_classes}")

        print("\n1. Predictive Uncertainty Metrics")
        print("-" * 65)
        print(self.metrics.round(4).to_string())

        if self.performance_metrics is not None:

            print("\n2. Supervised Performance and Scoring Metrics")
            print("-" * 65)
            print(self.performance_metrics.round(4).to_string())

            print("\n3. Probability Calibration Metrics")
            print("-" * 65)
            print(self.calibration_metrics.round(4).to_string())

    def sample_results(self):
        return self.per_sample.copy()

    def calibration_results(self):
        if self.calibration_table is None:
            raise ValueError("Provide y_true to calculate calibration metrics.")

        return self.calibration_table.copy()
    def plot_reliability_diagram(self, **kwargs):

        if self.calibration_table is None:
            raise ValueError(
                "Provide y_true to generate a reliability diagram."
            )

        from uqbench.plots import plot_reliability_diagram

        return plot_reliability_diagram(
            self.calibration_table,
            **kwargs
        )

    def plot_confidence_distribution(self, **kwargs):

        from uqbench.plots import plot_confidence_distribution

        return plot_confidence_distribution(
            self.probabilities,
            **kwargs
        )

    def plot_uncertainty_distribution(self, **kwargs):

        from uqbench.plots import plot_uncertainty_distribution

        return plot_uncertainty_distribution(
            self.probabilities,
            **kwargs
        )

def classification_report(
    probabilities, y_true=None, class_names=None, n_bins=15
):

    return ClassificationReport(
        probabilities=probabilities,
        y_true=y_true,
        class_names=class_names,
        n_bins=n_bins
    )
