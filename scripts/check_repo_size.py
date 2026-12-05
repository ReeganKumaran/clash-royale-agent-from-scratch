"""Fail when the tracked files exceed the competition's 10 MB repository limit."""

import subprocess
import sys
from pathlib import Path

LIMIT_BYTES = 10_000_000
ROOT = Path(__file__).resolve().parent.parent


def tracked_bytes() -> int:
    """Total size of every file git tracks, in bytes."""
    listing = subprocess.run(
        ["git", "ls-files", "-z"],  # noqa: S607 - git is resolved from PATH on purpose
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return sum((ROOT / name).stat().st_size for name in listing.split("\0") if name and (ROOT / name).is_file())


def main() -> int:
    """Print the total and return a non-zero exit status when it is over the limit."""
    total = tracked_bytes()
    sys.stdout.write(f"tracked files: {total:,} bytes (limit {LIMIT_BYTES:,})\n")
    return 0 if total <= LIMIT_BYTES else 1


if __name__ == "__main__":
    sys.exit(main())
