"""Reusable YAML degradation profiles (controlled synthetic approximations)."""

from degradelab.profiles.schema import (
    DEFAULT_APPROXIMATION_DISCLAIMER,
    PRESETS_DIR,
    DegradationProfile,
    list_profiles,
    load_profile,
    save_profile,
    validate_profile,
)

__all__ = [
    "DEFAULT_APPROXIMATION_DISCLAIMER",
    "PRESETS_DIR",
    "DegradationProfile",
    "list_profiles",
    "load_profile",
    "save_profile",
    "validate_profile",
]
