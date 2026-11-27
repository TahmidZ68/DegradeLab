"""Optional Matplotlib-based publication visualizations for DegradeLab."""

from degradelab.visualization._backend import save_figure
from degradelab.visualization.evaluation import (
    EvaluationSummaryPlots,
    plot_accuracy_vs_severity,
    plot_clean_vs_corrupted,
    plot_confusion_matrix,
    plot_evaluation_summary,
    plot_per_corruption_comparison,
)
from degradelab.visualization.images import (
    plot_comparison,
    plot_corruption_grid,
    plot_pipeline_steps,
    plot_profile,
    plot_severity_grid,
)

__all__ = [
    "EvaluationSummaryPlots",
    "plot_accuracy_vs_severity",
    "plot_clean_vs_corrupted",
    "plot_comparison",
    "plot_confusion_matrix",
    "plot_corruption_grid",
    "plot_evaluation_summary",
    "plot_per_corruption_comparison",
    "plot_pipeline_steps",
    "plot_profile",
    "plot_severity_grid",
    "save_figure",
]
