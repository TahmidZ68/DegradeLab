"""Example 07: Run numerical benchmark validation and ImageNet-C schedule comparison."""

from __future__ import annotations

from collections import defaultdict

from degradelab.benchmarks import (
    IMAGENET_C_PRIMARY_CORRUPTIONS,
    IMAGENET_C_VALIDATION_CORRUPTIONS,
    get_compatibility_matrix,
    get_validation_coverage_report,
    imagenet_c_registry,
    run_reference_validation_suite,
    run_stochastic_validation_suite,
)


def main() -> None:
    matrix = get_compatibility_matrix()
    status_counts: dict[str, int] = defaultdict(int)
    for entry in matrix:
        status_counts[entry.compatibility_status] += 1

    print(f"Audited {len(matrix)} DegradeLab-native corruptions:")
    for status, count in sorted(status_counts.items()):
        print(f"  - {status}: {count}")

    primary_in_reg = [
        name for name in imagenet_c_registry.list_names() if name in IMAGENET_C_PRIMARY_CORRUPTIONS
    ]
    validation_in_reg = [
        name
        for name in imagenet_c_registry.list_names()
        if name in IMAGENET_C_VALIDATION_CORRUPTIONS
    ]
    print(
        f"imagenet_c_registry entries: {len(imagenet_c_registry)} total "
        f"({len(primary_in_reg)} of 15 primary + {len(validation_in_reg)} validation)"
    )

    records = run_reference_validation_suite(severities=(1, 3, 5))
    det_bench = [r for r in records if r.schedule_source == "benchmark_imagenet_c"]
    det_native = [r for r in records if r.schedule_source == "degradelab"]
    stoch_records = run_stochastic_validation_suite(severities=(1,))

    max_det_mae = max(r.diff.mae for r in det_bench)
    max_nat_mae = max(r.diff.mae for r in det_native)
    max_stoch_err = max(r.abs_error for r in stoch_records)
    print(f"Deterministic reference entries max MAE vs inline formula: {max_det_mae:.6e}")
    print(f"Stochastic reference entries max distributional abs error (sev=1): {max_stoch_err:.6f}")
    print(f"DegradeLab-native deterministic max MAE vs ImageNet-C ref: {max_nat_mae:.6f}")

    cov_counts: dict[str, int] = defaultdict(int)
    for item in get_validation_coverage_report():
        cov_counts[(item.registry_name + ": " + item.validation_coverage)] += 1
    print("Validation coverage breakdown:")
    for label, count in sorted(cov_counts.items()):
        print(f"  - {label}: {count}")


if __name__ == "__main__":
    main()
