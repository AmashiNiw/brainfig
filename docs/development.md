# Development

```bash
python -m venv .venv && .venv/bin/pip install -e ".[test,brain,mat]"
.venv/bin/python -m pytest
```

Build these docs. The gallery runs every example, so the first build fetches the AAL volume through nilearn:

```bash
.venv/bin/pip install -e ".[docs,brain,mat]"
.venv/bin/sphinx-build -b html docs docs/_build/html
```

Pushes to `main` rebuild the site on GitHub Pages (`.github/workflows/docs.yml`).

Scripts:
- `scripts/make_readme_figures.py --out docs/images` remakes the pictures in the README and guide from synthetic data. `--only name.png` remakes just the ones you name.
- `scripts/build_aal116_yeo7.py`, `scripts/build_schaefer.py` and `scripts/build_yeo7_overlap.py` rebuild the atlas network tables (see {doc}`guide/atlases`).
