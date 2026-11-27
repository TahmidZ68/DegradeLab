"""Example 03: Inspect and apply a built-in YAML degradation profile."""

from __future__ import annotations

import numpy as np

from degradelab import DegradationPipeline, list_profiles, load_profile


def main() -> None:
    print("Built-in profiles:", list_profiles())
    profile = load_profile("nighttime_surveillance")
    print("Profile use case:", profile.use_case)
    print("Approximation disclaimer:", profile.disclaimer)

    image = np.full((64, 64, 3), 160, dtype=np.uint8)
    pipeline = DegradationPipeline(profile=profile, seed=42)
    result = pipeline.apply_with_metadata(image, image_id="gate_cam_01.png")
    print("Executed steps:", len(result.metadata.transformations))
    print("Output shape:", result.image.shape)


if __name__ == "__main__":
    main()
