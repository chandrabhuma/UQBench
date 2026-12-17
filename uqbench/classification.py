
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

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

    def export_results(self, output_dir="UQBench_Results",
                       formats=("csv", "png", "pdf")):
        """
        Export classification results and plots.

        Parameters
        ----------
        output_dir : str
            Directory where results will be saved.
        formats : tuple or list
            Supported formats: csv, png, pdf.

        Returns
        -------
        dict
            Paths of all exported files.
        """

        if isinstance(formats, str):
            formats = [formats]

        formats = [fmt.lower().lstrip(".") for fmt in formats]

        supported_formats = {"csv", "png", "pdf"}

        invalid_formats = set(formats) - supported_formats
        if invalid_formats:
            raise ValueError(
                f"Unsupported formats: {invalid_formats}. "
                "Choose from csv, png, pdf."
            )

        if not formats:
            raise ValueError("At least one export format must be selected.")

        output_dir = Path(output_dir)
        csv_dir = output_dir / "CSV"
        plots_dir = output_dir / "Plots"

        exported_files = {}

        # --------------------------------------------------
        # 1. Export CSV results
        # --------------------------------------------------
        if "csv" in formats:

            csv_dir.mkdir(parents=True, exist_ok=True)

            # Sample-level results
            sample_path = csv_dir / "sample_results.csv"
            self.sample_results().to_csv(sample_path, index=False)
            exported_files["sample_results"] = str(sample_path)

            # Aggregate uncertainty statistics
            uncertainty_path = csv_dir / "uncertainty_metrics.csv"
            self.metrics.to_csv(uncertainty_path, index_label='Metric')
            exported_files["uncertainty_metrics"] = str(uncertainty_path)

            # Combine available summary metrics
            summary_rows = []

            for metric, value in self.metrics["Mean"].items():
                summary_rows.append({
                    "Metric Group": "Predictive Uncertainty",
                    "Metric": metric,
                    "Value": value
                })

            if self.performance_metrics is not None:
                for metric, value in self.performance_metrics.items():
                    summary_rows.append({
                        "Metric Group": "Performance and Scoring",
                        "Metric": metric,
                        "Value": value
                    })

            if self.calibration_metrics is not None:
                for metric, value in self.calibration_metrics.items():
                    summary_rows.append({
                        "Metric Group": "Calibration",
                        "Metric": metric,
                        "Value": value
                    })

            summary_path = csv_dir / "summary_metrics.csv"
            pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
            exported_files["summary_metrics"] = str(summary_path)

            # Calibration bin results (only with ground-truth labels)
            if self.calibration_table is not None:
                calibration_path = csv_dir / "calibration_results.csv"
                self.calibration_results().to_csv(
                    calibration_path, index=False
                )
                exported_files["calibration_results"] = str(
                    calibration_path
                )

        # --------------------------------------------------
        # 2. Export plots
        # --------------------------------------------------
        plot_formats = [fmt for fmt in formats if fmt in ("png", "pdf")]

        if plot_formats:

            plots_dir.mkdir(parents=True, exist_ok=True)

            plot_functions = {
                "confidence_distribution":
                    self.plot_confidence_distribution,
                "uncertainty_distribution":
                    self.plot_uncertainty_distribution
            }

            # Reliability diagram requires ground-truth labels
            if self.calibration_table is not None:
                plot_functions["reliability_diagram"] = (
                    self.plot_reliability_diagram
                )

            for plot_name, plot_function in plot_functions.items():

                first_format = plot_formats[0]
                first_path = plots_dir / f"{plot_name}.{first_format}"

                # Generate plot and save in the first requested format
                result = plot_function(save_path=str(first_path))
                fig = result[0]

                exported_files[f"{plot_name}_{first_format}"] = str(
                    first_path
                )

                # Save the same figure in any additional formats
                for fmt in plot_formats[1:]:
                    additional_path = plots_dir / f"{plot_name}.{fmt}"

                    fig.savefig(
                        additional_path,
                        dpi=300,
                        bbox_inches="tight"
                    )

                    exported_files[f"{plot_name}_{fmt}"] = str(
                        additional_path
                    )

                plt.close(fig)

        print("\nUQBench: Export completed successfully.")
        print(f"Output directory: {output_dir.resolve()}")

        for name, path in exported_files.items():
            print(f"{name}: {path}")

        return exported_files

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
