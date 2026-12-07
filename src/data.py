import os
from pathlib import Path

import pandas as pd

FEATURES = ["buying", "maint", "doors", "persons", "lug_boot", "safety"]
TARGET = "class"
PROJECT = Path(__file__).resolve().parent.parent


def find_data_file():
    # Look for the data we already have before trying the internet.
    override = os.environ.get("CAR_DATA")
    if override and Path(override).is_file():
        return Path(override)

    bundled = PROJECT / "data" / "car.csv"
    if bundled.is_file():
        return bundled

    # Kaggle puts added datasets under /kaggle/input.
    kaggle = Path("/kaggle/input")
    if kaggle.exists():
        for pattern in ("**/car.csv", "**/car_evaluation.csv"):
            found = sorted(kaggle.glob(pattern))
            if found:
                return found[0]

    return None


def read_local_file(path):
    # Read the CSV and keep only the columns we actually use.
    frame = pd.read_csv(path, dtype=str)

    # Be forgiving if the file has an extra index column.
    if "class" not in frame.columns and frame.shape[1] >= 7:
        frame = frame.iloc[:, -7:]
        frame.columns = FEATURES + [TARGET]

    frame = frame[FEATURES + [TARGET]].reset_index(drop=True)
    return frame


def load_car_data():
    # This pretty much just returns X and y, using the local CSV when we can.
    path = find_data_file()

    if path is not None:
        frame = read_local_file(path)
    else:
        # No local copy, so grab it from UCI once and cache it.
        from ucimlrepo import fetch_ucirepo

        dataset = fetch_ucirepo(id=19)
        frame = dataset.data.features.copy()
        frame[TARGET] = dataset.data.targets.iloc[:, 0].to_numpy()

        try:
            cache = PROJECT / "data" / "car.csv"
            cache.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(cache, index=False)
        except OSError:
            pass

    X = frame[FEATURES].copy()
    y = frame[TARGET].copy()
    y.name = TARGET
    return X, y
