"""Example 02: Compose a reproducible multi-step degradation pipeline."""

from __future__ import annotations

import numpy as np

from degradelab import CorruptionStepConfig, DegradationPipeline


def main() -> None:
    image = np.full((64, 64, 3), 180, dtype=np.uint8)
    image[16:48, 16:48] = [40, 200, 120]

    pipeline = DegradationPipeline(
        steps=[
            ("low_light", 3),
            CorruptionStepConfig(
                corruption="motion_blur",
                severity=2,
                params={"angle": {"distribution": "uniform", "low": 0.0, "high": 180.0}},
            ),
            ("sensor_noise", 2),
            ("jpeg_compression", 3),
        ],
        seed=42,
        name="custom_low_light_capture",
    )

    res1 = pipeline.apply_with_metadata(image, image_id="sample_a.png")
    res2 = pipeline.apply_with_metadata(image, image_id="sample_a.png")
    assert np.array_equal(res1.image, res2.image)

    print("Pipeline:", res1.metadata.pipeline_name)
    for rec in res1.metadata.transformations:
        print(f"  Step {rec.step_index}: {rec.corruption} (s={rec.severity}) -> {rec.params}")


if __name__ == "__main__":
    main()
