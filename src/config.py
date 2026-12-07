import os
from pathlib import Path

# Everything gets written here. By default that is results/ inside the
# folder you ran the script from, which is perfect for Kaggle too.
RESULTS = Path(os.environ.get("RESULTS_DIR", Path.cwd() / "results"))
RESULTS.mkdir(parents=True, exist_ok=True)
