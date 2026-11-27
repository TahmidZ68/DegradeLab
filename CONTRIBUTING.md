# Contributing to DegradeLab

Thank you for your interest in contributing to **DegradeLab**! We welcome bug reports, documentation improvements, tests, and scientifically grounded new corruptions or evaluation metrics.

## Development Setup

```bash
git clone https://github.com/TahmidZ68/DegradeLab.git
cd DegradeLab
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev,viz]"
```

Optional CPU PyTorch support for running PyTorch integration tests:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Quality Checks

Before opening a pull request, please run the full check suite:

```bash
pytest --cov=degradelab --cov-report=term-missing
ruff check degradelab tests examples experiments
mypy degradelab tests
```

## Adding a New Corruption

1. Subclass `BaseCorruption` in the appropriate category under `degradelab/corruptions/<category>/`.
2. Register the class using `@register_corruption` and export it in `<category>/__init__.py` and `degradelab/corruptions/__init__.py`.
3. Define all five severity levels (`1..5`) in `severity_schedule()` using `SeveritySpec` with documented calibration notes.
4. Use **only** the passed `numpy.random.Generator` (`rng`) for stochasticity—never mutate global `numpy.random` or `random` state.
5. Validate all parameters strictly in `validate_params()`, raising `InvalidParameterError` on out-of-range or invalid types.
6. Support both RGB and grayscale inputs where applicable (and set `transforms_alpha = True` if your corruption warps spatial geometry).
7. Add deterministic, shape/dtype, boundary, and property tests under `tests/`.
8. Document the corruption, mathematical formulation, schedule, and physical limitations in `docs/corruptions.md`.

## Scientific Integrity Standards

- Do **not** claim ImageNet-C / CIFAR-10-C benchmark compatibility unless the exact official implementation, parameter schedule, and evaluation protocol have been independently verified.
- Clearly label synthetic models as controlled approximations rather than physically validated sensor or atmospheric simulations.
- Do not fabricate benchmark numbers or unverified citations.
