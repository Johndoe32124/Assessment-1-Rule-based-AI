# RB AI Research

Experiments comparing hand-authored rules, tree-derived rules and
sequentially induced rules on the Car Evaluation dataset (UCI id 19).

## Run everything locally

```bash
python install_requirements.py
python run_all.py
```

`install_requirements.py` is just a small wrapper around
`pip install -r requirements.txt`, so you do not need to remember the
command. Both scripts automatically use the project's `.venv` if it
exists, so `python run_all.py` works even when your default Python does
not have the packages installed. There is no `.env` file and nothing needs
to be configured before running.

That runs the whole pipeline in order:

1. `src/main.py` - decision trees at depths 2, 4, 6 plus the induced rule base
2. `src/manual_rules.py` - the manual rule variations V1, V2 and V3
3. `src/analyze_results.py` - combined comparison, 5-fold cross-validation, figures

Every file is written to `results/`. The data is bundled in
`data/car.csv`, so no internet connection is required. If that file is
missing, the loader downloads the dataset from UCI once and caches it.

The individual scripts still work on their own:

```bash
python src/main.py
python src/manual_rules.py
python src/analyze_results.py
```

## Project structure

```
RB_AI_Research/
  install_requirements.py   installs the Python packages
  requirements.txt          package list
  run_all.py                one command to run everything
  src/                      the Python modules
  data/car.csv              bundled dataset
  results/                  generated tables, rules and figures
```

## Files

| File | Purpose |
| --- | --- |
| `install_requirements.py` | Installs everything in `requirements.txt` |
| `requirements.txt` | Package list |
| `run_all.py` | Runs the three stages in order |
| `src/main.py` | Trees and induced rules |
| `src/manual_rules.py` | Hand-authored rule bases |
| `src/rule_engine.py` | Shared first-match rule executor and metrics |
| `src/rule_induction.py` | Sequential-covering rule induction |
| `src/tree_rules.py` | Converts a fitted tree into executable rules |
| `src/analyze_results.py` | Combines results, cross-validation, figures |
| `src/data.py` | Loads the dataset offline or from UCI |
| `src/config.py` | Chooses the results directory |
