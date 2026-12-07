import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

STAGES = [
    ("src/main.py", "Trees and induced rules"),
    ("src/manual_rules.py", "Hand-written rule bases"),
    ("src/analyze_results.py", "Cross-validation and figures"),
]

NEEDED = ("numpy", "pandas", "sklearn", "matplotlib", "seaborn")


def missing_packages(python):
    # Ask a Python interpreter which of our packages it can actually find.
    code = (
        "import importlib.util\n"
        f"names = {list(NEEDED)!r}\n"
        "missing = [\n"
        "    name for name in names\n"
        "    if importlib.util.find_spec(name) is None\n"
        "]\n"
        "print(','.join(missing))\n"
    )

    try:
        result = subprocess.run(
            [str(python), "-c", code],
            capture_output=True,
            text=True,
        )
    except OSError:
        return list(NEEDED)

    if result.returncode != 0:
        return list(NEEDED)

    found = result.stdout.strip().split(",")
    return [name for name in found if name]


def find_python():
    # First try the Python that launched us, then the project's .venv.
    candidates = [Path(sys.executable)]
    venv = ROOT / ".venv"
    candidates.append(venv / "Scripts" / "python.exe")
    candidates.append(venv / "bin" / "python")

    checked = set()

    for candidate in candidates:
        key = str(candidate).lower()
        if key in checked or not candidate.is_file():
            continue
        checked.add(key)
        if not missing_packages(candidate):
            return candidate

    return None


def main():
    # A fixed hash seed just keeps the rule text order stable.
    environment = dict(os.environ)
    environment.setdefault("PYTHONHASHSEED", "0")

    python = find_python()

    if python is None:
        print(
            "Some required packages are missing from your Python.",
            file=sys.stderr,
        )
        print(
            f"Run this first: {sys.executable} install_requirements.py",
            file=sys.stderr,
        )
        return 1

    print(f"Using Python: {python}")

    for index, (script, title) in enumerate(STAGES, start=1):
        print()
        print("=" * 78)
        print(f"STAGE {index}/{len(STAGES)}: {title} ({script})")
        print("=" * 78)
        print(flush=True)

        # Run each file as its own normal Python program.
        result = subprocess.run(
            [str(python), str(ROOT / script)],
            cwd=Path.cwd(),
            env=environment,
        )

        if result.returncode != 0:
            print(
                f"\nStage {index} failed with exit code "
                f"{result.returncode}. Stopping.",
                file=sys.stderr,
            )
            return result.returncode

    print("\nAll stages finished successfully.")
    print(f"Results saved in: {(Path.cwd() / 'results').resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
