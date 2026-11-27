"""Dataset discovery and non-destructive processing."""

from degradelab.datasets.processor import (
    DatasetManifest,
    DatasetManifestEntry,
    DatasetProcessingSummary,
    discover_dataset_files,
    process_dataset,
)

__all__ = [
    "DatasetManifest",
    "DatasetManifestEntry",
    "DatasetProcessingSummary",
    "discover_dataset_files",
    "process_dataset",
]
