# Contributing

Thanks for considering a contribution.

## Setup

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

The CPU-only wheel index keeps the install small; use the default index if you
need CUDA locally.

## Making changes

- Keep modules small (< 300 lines) and functions short (< 50 lines).
- Type hints everywhere; `mypy src` runs in strict mode.
- Add or update unit tests for any new metric or check. Tests never touch the
  network — dataset-dependent tests are marked `datasets` and skipped by
  default (opt in with `pytest --run-datasets`).
- Before opening a pull request, run:

```bash
ruff check .
ruff format --check .
mypy src
pytest --cov --cov-fail-under=85
```

- Commit messages follow the conventional-commit style (`feat:`, `fix:`, `docs:`, ...).

## Reporting a vulnerability

Please open a private security advisory rather than a public issue.
