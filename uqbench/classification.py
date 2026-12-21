
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from uqbench.plots.classification_plots import (
    plot_risk_coverage_curve
)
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

from uqbench.metrics.calibration import (
    calibration_errors,
    adaptive_calibration_error,
    classwise_calibration_error,
    rms_calibration_error,
    thresholded_adaptive_calibration_error
)
from uqbench.metrics.conformal import (
    conformal_prediction_metrics
)

from uqbench.metrics.selective import (
    selective_prediction_metrics,
    risk_coverage_curve,
    area_under_risk_coverage_curve,
    excess_area_under_risk_coverage_curve
)

class ClassificationReport:

    def __init__(
        self, probabilities, y_true=None,
        class_names=None, n_bins=15
    ):

        self.probabilities = _validate_probabilities(probabilities)

        self.n_samples, self.n_classes = self.probabilities.shape

        if class_names is not None:
            if not isinstance(class_names, (list, tuple, np.ndarray)):
                raise TypeError(
                    "class_names must be a list, tuple, or NumPy array."
                )

            if isinstance(class_names, np.ndarray) and class_names.ndim != 1:
                raise ValueError("class_names must be one-dimensional.")

            if len(class_names) != self.n_classes:
                raise ValueError(
                    "Number of class names must match number of classes."
                )

            if not all(isinstance(name, str) for name in class_names):
                raise TypeError("All class names must be strings.")

            class_names = [name.strip() for name in class_names]

            if any(not name for name in class_names):
                raise ValueError("Class names must not be empty.")

            if len(set(class_names)) != len(class_names):
                raise ValueError("Class names must be unique.")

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
        self.adaptive_calibration_table = None
        self.classwise_calibration_table = None
        # Selective prediction results
        self.conformal_metrics = None
        self.conformal_prediction_sets = None
        self.selective_metrics = None
        self.accepted_mask = None
        self.risk_coverage_table = None
        self.aurc = None
        self.eaurc = None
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

            adaptive_calibration = adaptive_calibration_error(
                self.probabilities,
                self.y_true,
                n_bins=n_bins
            )

            classwise_calibration = classwise_calibration_error(
                self.probabilities,
                self.y_true,
                n_bins=n_bins
            )
            rms_calibration = rms_calibration_error(
                self.probabilities,
                self.y_true,
                n_bins=n_bins
            )

            tace_calibration = thresholded_adaptive_calibration_error(
                self.probabilities,
                self.y_true,
                n_bins=n_bins
            )
            self.calibration_metrics = pd.Series({
                "Expected Calibration Error": calibration["ECE"],
                "Maximum Calibration Error": calibration["MCE"],
                "Adaptive Expected Calibration Error":
                    adaptive_calibration["Adaptive_ECE"],
                "Classwise Expected Calibration Error":
                    classwise_calibration["Classwise_ECE"],
                "Root Mean Squared Calibration Error":
                    rms_calibration["RMSCE"],
                "Thresholded Adaptive Calibration Error":
                    tace_calibration["TACE"]
            }, name="Value")

            self.calibration_table = pd.DataFrame(
                calibration["bin_results"]
            )

            self.adaptive_calibration_table = pd.DataFrame(
                adaptive_calibration["bin_results"]
            )

            self.classwise_calibration_table = pd.DataFrame([
                {
                    "class": item["class"],
                    "Classwise_ECE": item["Classwise_ECE"]
                }
                for item in classwise_calibration["class_results"]
            ])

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

        if self.selective_metrics is not None or self.aurc is not None:

            print("\n4. Selective Prediction Metrics")
            print("-" * 65)

            if self.selective_metrics is not None:
                display_metrics = self.selective_metrics[
                    ["Coverage", "Selective Risk"]
                ]
                print(display_metrics.round(4).to_string())

            if self.aurc is not None:
                print(f"{'AURC':<35} {self.aurc:.4f}")

            if self.eaurc is not None:
                print(f"{'Excess AURC (E-AURC)':<35} {self.eaurc:.4f}")

        if self.conformal_metrics is not None:

            print("\n5. Conformal Prediction Metrics")
            print("-" * 65)
            print(self.conformal_metrics.round(4).to_string())

    def __str__(self):
        """
        Return the readable classification report as a string.
        """
        from io import StringIO
        from contextlib import redirect_stdout

        buffer = StringIO()

        with redirect_stdout(buffer):
            self.summary()

        return buffer.getvalue().rstrip()

    def __repr__(self):
        """
        Return a concise representation of the report object.
        """
        return (
            f"ClassificationReport("
            f"n_samples={self.n_samples}, "
            f"n_classes={self.n_classes})"
        )

    def sample_results(self):
        return self.per_sample.copy()


    def conformal_prediction_results(self, prediction_sets):
        """
        Evaluate externally generated conformal prediction sets.

        Parameters
        ----------
        prediction_sets : array-like of shape (n_samples, n_classes)
            Boolean matrix indicating the classes included in each
            prediction set.

        Returns
        -------
        pandas.Series
            Empirical coverage, average set size, singleton rate,
            and empty set rate.
        """

        if self.y_true is None:
            raise ValueError(
                "Ground-truth labels are required for conformal prediction."
            )

        results = conformal_prediction_metrics(
            prediction_sets,
            self.y_true
        )

        self.conformal_metrics = pd.Series({
            "Empirical Coverage": results["empirical_coverage"],
            "Average Set Size": results["average_set_size"],
            "Singleton Rate": results["singleton_rate"],
            "Empty Set Rate": results["empty_set_rate"]
        }, name="Value")

        self.conformal_prediction_sets = np.asarray(
            prediction_sets
        ).copy()

        return self.conformal_metrics.copy()


    def plot_prediction_set_size_distribution(self, **kwargs):
        """Plot the distribution of conformal prediction set sizes."""

        if self.conformal_prediction_sets is None:
            raise ValueError(
                "Calculate conformal prediction results first."
            )

        from uqbench.plots import plot_prediction_set_size_distribution

        return plot_prediction_set_size_distribution(
            self.conformal_prediction_sets,
            **kwargs
        )

    def plot_classwise_coverage(self, **kwargs):
        """Plot empirical conformal prediction coverage for each class."""

        if self.conformal_prediction_sets is None or self.y_true is None:
            raise ValueError(
                "Calculate conformal prediction results first."
            )

        from uqbench.plots import plot_classwise_coverage

        return plot_classwise_coverage(
            self.conformal_prediction_sets,
            self.y_true,
            class_names=self.class_names,
            **kwargs
        )

    def selective_prediction_results(self, threshold=0.5):
        """
        Calculate confidence-based selective prediction metrics.

        Samples are accepted when their maximum predicted probability
        is greater than or equal to the specified threshold.

        Parameters
        ----------
        threshold : float, default=0.5
            Minimum confidence required to accept a prediction.

        Returns
        -------
        pandas.Series
            Coverage, selective risk, accepted count, rejected count,
            and confidence threshold.
        """
        if self.y_true is None:
            raise ValueError(
                "Ground-truth labels are required for selective prediction."
            )

        results = selective_prediction_metrics(
            self.probabilities,
            self.y_true,
            threshold=threshold
        )

        self.accepted_mask = results["accepted_mask"]

        self.selective_metrics = pd.Series({
            "Threshold": results["threshold"],
            "Coverage": results["coverage"],
            "Selective Risk": results["selective_risk"],
            "Accepted Samples": results["accepted_count"],
            "Rejected Samples": results["rejected_count"]
        }, name="Value")

        return self.selective_metrics.copy()
    def risk_coverage_results(self):
        """
        Calculate the risk-coverage curve and AURC.

        Returns
        -------
        pandas.DataFrame
            Coverage, selective risk, and confidence threshold
            at each point of the risk-coverage curve.

        Notes
        -----
        The AURC value is available through self.aurc.
        """
        if self.y_true is None:
            raise ValueError(
                "Ground-truth labels are required for risk-coverage analysis."
            )

        curve = risk_coverage_curve(
            self.probabilities,
            self.y_true
        )

        self.aurc = area_under_risk_coverage_curve(
            self.probabilities,
            self.y_true
        )

        self.eaurc = excess_area_under_risk_coverage_curve(
            self.probabilities,
            self.y_true
        )

        thresholds = np.concatenate(([np.nan], curve["thresholds"]))

        self.risk_coverage_table = pd.DataFrame({
            "Coverage": curve["coverage"],
            "Risk": curve["risk"],
            "Threshold": thresholds
        })

        return self.risk_coverage_table.copy()
    def plot_risk_coverage_curve(self, save_path=None, figsize=(8, 6)):
        """
        Plot the risk-coverage curve.

        If risk-coverage results have not been calculated,
        they are calculated automatically.
        """
        if self.y_true is None:
            raise ValueError(
                "Ground-truth labels are required for risk-coverage plotting."
            )

        if self.risk_coverage_table is None:
            self.risk_coverage_results()

        return plot_risk_coverage_curve(
            risk_coverage_table=self.risk_coverage_table,
            aurc=self.aurc,
            save_path=save_path,
            figsize=figsize
        )
    def calibration_results(self):
        if self.calibration_table is None:
            raise ValueError("Provide y_true to calculate calibration metrics.")

        return self.calibration_table.copy()

    def classwise_calibration_results(self):
        """Return per-class calibration error results."""
        if self.classwise_calibration_table is None:
            raise ValueError(
                "Provide y_true to calculate classwise calibration metrics."
            )

        return self.classwise_calibration_table.copy()
    def plot_classwise_calibration(self, **kwargs):
        """
        Plot classwise Expected Calibration Error.
        """

        if self.classwise_calibration_table is None:
            raise ValueError(
                "Provide y_true to generate a classwise calibration plot."
            )

        from uqbench.plots import plot_classwise_ece

        return plot_classwise_ece(
            self.classwise_calibration_table,
            class_names=self.class_names,
            **kwargs
        )

    def adaptive_calibration_results(self):
        """Return the adaptive calibration bin results."""
        if self.adaptive_calibration_table is None:
            raise ValueError(
                "Provide y_true to calculate adaptive calibration metrics."
            )

        return self.adaptive_calibration_table.copy()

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

            # Conformal prediction metrics
            if self.conformal_metrics is not None:
                for metric, value in self.conformal_metrics.items():
                    summary_rows.append({
                        "Metric Group": "Conformal Prediction",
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
            # Adaptive calibration bin results
            if self.adaptive_calibration_table is not None:
                adaptive_calibration_path = (
                    csv_dir / "adaptive_calibration_results.csv"
                )

                self.adaptive_calibration_results().to_csv(
                    adaptive_calibration_path,
                    index=False
                )

                exported_files["adaptive_calibration_results"] = str(
                    adaptive_calibration_path
                )

            # Classwise calibration results
            if self.classwise_calibration_table is not None:
                classwise_path = (
                    csv_dir / "classwise_calibration_results.csv"
                )

                self.classwise_calibration_results().to_csv(
                    classwise_path,
                    index=False
                )

                exported_files["classwise_calibration_results"] = str(
                    classwise_path
                )
            # Risk-coverage results
            if self.y_true is not None:
                risk_coverage_path = (
                    csv_dir / "risk_coverage_results.csv"
                )

                risk_coverage = self.risk_coverage_results().copy()
                risk_coverage["AURC"] = self.aurc

                risk_coverage.to_csv(
                    risk_coverage_path,
                    index=False
                )

                exported_files["risk_coverage_results"] = str(
                    risk_coverage_path
                )

            # Conformal prediction results
            if self.conformal_prediction_sets is not None:
                prediction_sets = self.conformal_prediction_sets

                covered = prediction_sets[
                    np.arange(self.n_samples), self.y_true
                ]

                conformal_data = {
                    "true_class": self.y_true,
                    "prediction_set_size": np.sum(
                        prediction_sets, axis=1
                    ),
                    "covered": covered
                }

                if self.class_names is not None:
                    class_columns = [
                        f"class_{i} ({name})"
                        for i, name in enumerate(self.class_names)
                    ]
                else:
                    class_columns = [
                        f"class_{i}" for i in range(self.n_classes)
                    ]

                for class_index, column_name in enumerate(class_columns):
                    conformal_data[column_name] = prediction_sets[
                        :, class_index
                    ]

                conformal_path = (
                    csv_dir / "conformal_prediction_results.csv"
                )

                pd.DataFrame(conformal_data).to_csv(
                    conformal_path, index=False
                )

                exported_files["conformal_prediction_results"] = str(
                    conformal_path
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

            # Reliability diagrams require ground-truth labels
            if self.calibration_table is not None:
                plot_functions["reliability_diagram"] = (
                    self.plot_reliability_diagram
                )

            # Adaptive reliability diagram
            if self.adaptive_calibration_table is not None:
                plot_functions["adaptive_reliability_diagram"] = (
                    self.plot_adaptive_reliability_diagram
                )
            # Classwise ECE plot
            if self.classwise_calibration_table is not None:
                plot_functions["classwise_ece"] = (
                    self.plot_classwise_calibration
                )
            # Risk-coverage curve
            if self.y_true is not None:
                plot_functions["risk_coverage_curve"] = (
                    self.plot_risk_coverage_curve
                )

            # Conformal prediction plots
            if self.conformal_prediction_sets is not None:
                plot_functions["conformal_set_size_distribution"] = (
                    self.plot_prediction_set_size_distribution
                )
                plot_functions["conformal_classwise_coverage"] = (
                    self.plot_classwise_coverage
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
    def plot_adaptive_reliability_diagram(self, **kwargs):
        """
        Plot the adaptive calibration reliability diagram.
        """

        if self.adaptive_calibration_table is None:
            raise ValueError(
                "Provide y_true to generate an adaptive reliability diagram."
            )

        from uqbench.plots import plot_reliability_diagram

        return plot_reliability_diagram(
            self.adaptive_calibration_table,
            title="Adaptive Reliability Diagram",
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
