# Contributing

Thanks for helping improve AirShield.

## Set up

```bash
git clone https://github.com/Chandan735729/airshield.git && cd airshield
python -m venv .venv && source .venv/bin/activate     # Windows: .\.venv\Scripts\Activate.ps1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python scripts/download_models.py
python -m pytest tests -q
```

## Guidelines

- Open an issue first for larger changes; keep pull requests focused.
- Add or update a test in `tests/` for behaviour you change. The web-app tests use a fake engine, so they run without models.
- Report results only from data that was not used for calibration, and regenerate `docs/RESULTS.md` with `python scripts/make_report.py`.
- Do not commit datasets, model weights or personal data (they are git-ignored).
- Security issues: please open a private security advisory on GitHub instead of a public issue.
