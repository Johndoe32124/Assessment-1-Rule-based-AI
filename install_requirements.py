import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REQUIREMENTS = ROOT / "requirements.txt"


def find_python():
    # Use the project's own environment when it exists, so packages land in the same place run_all.py will look for them.
    venv = ROOT / ".venv"

    for candidate in [
        venv / "Scripts" / "python.exe",
        venv / "bin" / "python",
    ]:
        if candidate.is_file():
            return candidate

    return Path(sys.executable)


def main():
    if not REQUIREMENTS.is_file():
        print(f"Could not find {REQUIREMENTS}")
        return 1

    python = find_python()
    print(f"Using Python: {python}")
    print(f"Installing packages from {REQUIREMENTS.name} ...")

    result = subprocess.run(
        [str(python), "-m", "pip", "install", "-r", str(REQUIREMENTS)]
    )

    if result.returncode == 0:
        print("\nAll set. Now run: python run_all.py")
    else:
        print("\nInstall failed. Check the pip output above.")

    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
