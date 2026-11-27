"""Tests for deterministic random seed management."""

from __future__ import annotations

import numpy as np
import pytest

from degradelab.core.random import SeedManager, derive_seed, make_generator


def test_derive_seed_is_deterministic() -> None:
    s1 = derive_seed(42, "image", "cat.png", "step", 0)
    s2 = derive_seed(42, "image", "cat.png", "step", 0)
    s3 = derive_seed(42, "image", "dog.png", "step", 0)
    assert s1 == s2
    assert s1 != s3
    assert 0 <= s1 < (1 << 64)


def test_derive_seed_requires_parts() -> None:
    with pytest.raises(ValueError, match="At least one"):
        derive_seed()


def test_make_generator_rejects_invalid_seeds() -> None:
    with pytest.raises(ValueError, match="not bool"):
        make_generator(True)
    with pytest.raises(ValueError, match="non-negative"):
        make_generator(-1)


def test_make_generator_produces_reproducible_streams() -> None:
    g1, seed1 = make_generator(12345)
    g2, seed2 = make_generator(12345)
    assert seed1 == seed2 == 12345
    np.testing.assert_array_equal(g1.random(10), g2.random(10))


def test_make_generator_without_seed_returns_realized_seed() -> None:
    g1, realized = make_generator(None)
    assert isinstance(realized, int)
    assert realized >= 0
    g2, _ = make_generator(realized)
    np.testing.assert_array_equal(g1.normal(size=8), g2.normal(size=8))


def test_seed_manager_image_and_step_determinism() -> None:
    sm1 = SeedManager(base_seed=99)
    sm2 = SeedManager(base_seed=99)

    assert sm1.seed_for_image("a.jpg") == sm2.seed_for_image("a.jpg")
    assert sm1.seed_for_image("a.jpg") != sm1.seed_for_image("b.jpg")

    g1, s1 = sm1.generator_for_step(0, "gaussian_noise", image_id="a.jpg")
    g2, s2 = sm2.generator_for_step(0, "gaussian_noise", image_id="a.jpg")
    _g3, s3 = sm1.generator_for_step(1, "gaussian_noise", image_id="a.jpg")

    assert s1 == s2
    assert s1 != s3
    np.testing.assert_array_equal(g1.random(5), g2.random(5))


def test_seed_manager_does_not_touch_global_numpy_rng() -> None:
    np.random.seed(7)
    expected = np.random.random(4)

    np.random.seed(7)
    sm = SeedManager(base_seed=42)
    g, _ = sm.generator_for_step(0, "gaussian_noise")
    _ = g.random(100)
    actual = np.random.random(4)

    np.testing.assert_array_equal(actual, expected)
