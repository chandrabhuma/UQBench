import numpy as np
from uqbench import classification_report

# Reproducibility
np.random.seed(42)

# Generate example probabilities for 100 samples and 3 classes
probabilities = np.random.dirichlet(
    alpha=[2, 2, 2],
    size=100
)

# Example ground-truth class labels
y_true = np.random.randint(0, 3, size=100)

class_names = ["Class A", "Class B", "Class C"]

# Generate UQBench classification report
report = classification_report(
    probabilities=probabilities,
    y_true=y_true,
    class_names=class_names
)

# Calculate selective prediction and risk-coverage results
selective_results = report.selective_prediction_results(
    threshold=0.7
)

risk_coverage = report.risk_coverage_results()

# Display complete classification summary
print("\nUQBench Classification Report")
report.summary()

# Display per-sample results
print("\nPer-sample results:")
print(report.sample_results().head())

# Display calibration results, including TACE
print("\nCalibration results:")
print(report.calibration_results())

# Display selective prediction results
print("\nSelective prediction results:")
print(selective_results)

# Display AURC and E-AURC
print("\nRisk-coverage results:")
print(risk_coverage)

print("AURC:", report.aurc)
print("E-AURC:", report.eaurc)

# Generate visualizations
report.plot_reliability_diagram()
report.plot_confidence_distribution()
report.plot_uncertainty_distribution()
report.plot_risk_coverage_curve()
