"""Central registry for discovering and instantiating DegradeLab corruptions."""

from __future__ import annotations

from collections.abc import Callable

from degradelab.core.base import (
    BaseCorruption,
    DuplicateCorruptionError,
    UnknownCorruptionError,
)
from degradelab.core.config import CorruptionInfo


class CorruptionRegistry:
    """Thread-safe registry mapping corruption names to ``BaseCorruption`` classes."""

    def __init__(self) -> None:
        self._entries: dict[str, type[BaseCorruption]] = {}

    def register(
        self,
        corruption_cls: type[BaseCorruption] | None = None,
        *,
        overwrite: bool = False,
    ) -> Callable[[type[BaseCorruption]], type[BaseCorruption]] | type[BaseCorruption]:
        """Register a ``BaseCorruption`` subclass. Can be used as a decorator or method."""

        def _decorator(cls: type[BaseCorruption]) -> type[BaseCorruption]:
            if not isinstance(cls, type) or not issubclass(cls, BaseCorruption):
                raise TypeError(
                    f"Registered object must be a BaseCorruption subclass, got {cls!r}."
                )
            name = getattr(cls, "name", "").strip()
            category = getattr(cls, "category", "").strip()
            if not name:
                raise ValueError(f"Corruption class {cls.__name__} must define a non-empty 'name'.")
            if not category:
                raise ValueError(
                    f"Corruption class {cls.__name__} must define a non-empty 'category'."
                )
            if name in self._entries and not overwrite:
                raise DuplicateCorruptionError(
                    f"Corruption '{name}' is already registered by {self._entries[name].__name__}."
                )

            # Instantiate once to validate severity schedule contract at registration time.
            instance = cls()
            schedule = instance.severity_schedule()
            if set(schedule.keys()) != {1, 2, 3, 4, 5}:
                raise ValueError(
                    f"Corruption '{name}' severity_schedule() must define levels 1..5, "
                    f"got {sorted(schedule.keys())}."
                )
            self._entries[name] = cls
            return cls

        if corruption_cls is not None:
            return _decorator(corruption_cls)
        return _decorator

    def has(self, name: str) -> bool:
        """Return ``True`` if ``name`` is registered."""
        return name in self._entries

    def get_class(self, name: str) -> type[BaseCorruption]:
        """Return the registered ``BaseCorruption`` subclass for ``name``."""
        if name not in self._entries:
            available = ", ".join(sorted(self._entries.keys())) or "<none>"
            raise UnknownCorruptionError(
                f"Unknown corruption '{name}'. Registered corruptions: {available}."
            )
        return self._entries[name]

    def get(self, name: str) -> BaseCorruption:
        """Instantiate and return a ``BaseCorruption`` by registered name."""
        return self.get_class(name)()

    def list_names(self, category: str | None = None) -> list[str]:
        """Return sorted corruption names, optionally filtered by ``category``."""
        if category is None:
            return sorted(self._entries.keys())
        return sorted(
            name for name, cls in self._entries.items() if cls.category == category
        )

    def list_categories(self) -> list[str]:
        """Return sorted unique corruption categories."""
        return sorted({cls.category for cls in self._entries.values()})

    def list_info(self, category: str | None = None) -> list[CorruptionInfo]:
        """Return sorted ``CorruptionInfo`` descriptors, optionally filtered by category."""
        return [self.get(name).info() for name in self.list_names(category=category)]

    def clear(self) -> None:
        """Clear all registered corruptions (primarily useful for isolated tests)."""
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._entries


registry = CorruptionRegistry()


def register_corruption(
    corruption_cls: type[BaseCorruption] | None = None,
    *,
    overwrite: bool = False,
) -> Callable[[type[BaseCorruption]], type[BaseCorruption]] | type[BaseCorruption]:
    """Register a ``BaseCorruption`` subclass in the global DegradeLab registry."""
    return registry.register(corruption_cls, overwrite=overwrite)
