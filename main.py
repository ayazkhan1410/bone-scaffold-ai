"""Single entry point for the bone scaffold design tool.

    python main.py                 run the whole project
    python main.py predict ...     predict the properties of one design
    python main.py optimise ...    search for designs that match a bone type

The first run creates a private Python environment and installs the
libraries in requirements.txt into it. Later runs reuse that environment
and work offline.

This file uses only the standard library, so it can start on a fresh
Python install.
"""

import hashlib
import os
import subprocess
import sys
from pathlib import Path

from scaffold.lock import only_one

PROJECT_DIR = Path(__file__).resolve().parent
REQUIREMENTS = PROJECT_DIR / "requirements.txt"
# Kept outside the project so that OneDrive and similar tools do not sync
# thousands of files. The name belongs to this tool, so it is safe to rebuild.
ENV_DIR = Path.home() / ".bone_scaffold_env"
BIN_DIR = ENV_DIR / ("Scripts" if os.name == "nt" else "bin")
ENV_PYTHON = BIN_DIR / ("python.exe" if os.name == "nt" else "python")
STAMP = ENV_DIR / "installed.txt"
MIN_PYTHON = (3, 10)


def requirements_id() -> str:
    """Return an ID that changes with requirements.txt or the Python used."""
    text = REQUIREMENTS.read_text(encoding="utf-8")
    return hashlib.sha256(f"{sys.version_info[:2]}{text}".encode()).hexdigest()


def environment_ready() -> bool:
    """Check that the current requirements.txt is installed."""
    return (
        ENV_PYTHON.exists()
        and STAMP.exists()
        and STAMP.read_text(encoding="utf-8").strip() == requirements_id()
    )


def env_python(*arguments: str) -> list[str]:
    """Build a command for the private Python.

    The -E option ignores PYTHONPATH and similar settings, which could
    otherwise load the wrong libraries.
    """
    return [str(ENV_PYTHON), "-E", *arguments]


def create_environment() -> None:
    """Create the private environment and install the required libraries."""
    print(
        "First run: installing the required libraries. This downloads about "
        "250 MB, so it takes a few minutes on a fast connection and longer "
        "on a slow one.",
        flush=True,
    )
    # --clear empties any unfinished or outdated environment first.
    subprocess.run(
        [sys.executable, "-m", "venv", "--clear", str(ENV_DIR)], check=True
    )
    pip_options = "--disable-pip-version-check --timeout 120 --retries 10"
    subprocess.run(
        env_python("-m", "pip", "install", *pip_options.split())
        + ["-r", str(REQUIREMENTS)],
        check=True,
    )
    # Written last, so an interrupted install is never mistaken for a good one.
    STAMP.write_text(requirements_id(), encoding="utf-8")
    print("Libraries installed.\n", flush=True)


def prepare_environment() -> None:
    """Install the libraries if needed and explain any failure."""
    if environment_ready():
        return
    busy = (
        "Setup is already running in another window. Wait for it to finish, "
        "then run this command again."
    )
    try:
        with only_one("setup", busy):
            # Another window may have finished while this one was starting.
            if not environment_ready():
                create_environment()
    except subprocess.CalledProcessError:
        sys.exit(
            "Setup failed while installing the libraries (see the messages "
            "above).\nCheck the internet connection and run the same command "
            "again. Finished downloads are kept."
        )
    except OSError as error:
        sys.exit(
            f"Setup failed: {error}\nClose any other window that is using "
            "this tool, check the free disk space, then run it again."
        )


def main() -> int:
    """Prepare the environment if needed, then run the tool inside it."""
    if sys.version_info < MIN_PYTHON or sys.maxsize < 2**32:
        sys.exit(
            "This tool needs a 64-bit Python, version 3.10 or newer. "
            "Download it from https://www.python.org"
        )
    if Path(sys.prefix).resolve() == ENV_DIR.resolve():
        from scaffold.cli import run

        return run(sys.argv[1:])

    # Started with the normal Python, so restart inside the environment.
    try:
        prepare_environment()
        command = env_python(str(PROJECT_DIR / "main.py"), *sys.argv[1:])
        return subprocess.run(command).returncode
    except KeyboardInterrupt:
        print("Stopped.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
