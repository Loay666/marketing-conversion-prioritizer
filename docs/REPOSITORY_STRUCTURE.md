# Repository structure

| Path | Purpose |
| --- | --- |
| `README.md` | Project entry point and template status |
| `config.py` | Paths, target name, split seed, and threshold placeholders |
| `requirements.txt` | Libraries to install in a later phase |
| `pytest.ini` | Test discovery settings |
| `.gitignore` | Ignores environments, caches, datasets, and model files |
| `docs/` | Overview, data notes, method, evaluation plan, and task split |
| `members/` | One README per member |
| `data/raw/` | Future location of the untouched source file |
| `data/processed/` | Future location of generated tables |
| `models/` | Future location of saved pipelines |
| `notebooks/` | Section outlines only |
| `src/` | Importable placeholders |
| `tests/` | Skipped tests that name the behavior to add |
| `app/` | Future Streamlit entry point |

Notebooks must stay free of saved outputs until an implementation run is intentionally committed.
