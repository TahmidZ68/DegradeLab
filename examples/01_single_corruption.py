"""Example 01: Apply a single controlled corruption with provenance metadata."""

from __future__ import annotations

import numpy as np

from degradelab import registry


def make_synthetic_image(size: int = 64) -> np.ndarray:
    """Create a deterministic synthetic RGB test image."""
    grad = np.linspace(20, 220, size, dtype=np.uint8)
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:, :, 0] = grad[None, :]
    img[:, :, 1] = grad[:, None]
    img[16:48, 16:48] = [230, 50, 90]
    return img


def main() -> None:
    image = make_synthetic_image()
    corruption = registry.get("gaussian_noise")

    result = corruption.apply_with_metadata(
        image,
        severity=3,
        seed=42,
        image_id="synthetic_01.png",
    )
    print("Applied corruption:", result.metadata.transformations[0].corruption)
    print("Severity:", result.metadata.transformations[0].severity)
    print("Resolved params:", result.metadata.transformations[0].params)
    print("Output shape & dtype:", result.image.shape, result.image.dtype)


if __name__ == "__main__":
    main()
