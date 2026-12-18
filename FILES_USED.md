# Files in this project

Top-level files:
- `main.py` — the only file you need to run.
- `plate_model.py` — rectangular plate dimensions, material layers,
  honeycomb geometry and four-edge clamping.
- `honeycomb.py` — equivalent honeycomb material-property equations.
- `analysis.py` — modal analysis, static deflection, design comparison,
  numerical checks and the optional subsonic sweep.
- `requirements.txt` — Python dependencies.
- `README.md` — setup and modelling notes.

The `plate/` folder contains the original plate mechanics package modules
used by the model:
- `plate.py` — rectangular plate equations and airflow contribution.
- `laminate.py` — layered material and sandwich stiffness.
- `solver.py` — modal and harmonic solvers.
- `trail_function.py` — basis functions used by the plate solution.
- `quadrature.py` — numerical integration.
- `misc.py` — small numerical helpers.
- `viewer.py` — result viewing helpers.
- `__init__.py` — makes `plate` a Python package.

The old standalone `sub_example_1.py` and `flutter_bounds.py` scripts have
been replaced by the simpler menu and analysis functions. The wing geometry
is not used; all analyses remain on a rectangular plate.
