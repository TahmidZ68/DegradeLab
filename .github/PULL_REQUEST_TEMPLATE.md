## Summary

Describe the changes and motivation concisely.

## Checklist

- [ ] Preserves determinism and isolated `numpy.random.Generator` usage (no hidden global RNG state).
- [ ] Preserves backward compatibility with existing public APIs and severity schedules.
- [ ] Added or updated unit/property tests under `tests/`.
- [ ] Updated relevant documentation (`README.md` or `docs/`).
- [ ] Verified locally:
  - [ ] `pytest --cov=degradelab`
  - [ ] `ruff check degradelab tests`
  - [ ] `mypy degradelab tests`
