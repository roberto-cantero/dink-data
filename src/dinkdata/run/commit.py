"""The checked-out commit, as run.json and eval rows record it."""

import re
import subprocess


def git_commit() -> str:
    """The checked-out commit, so a file says which code made it. A tree with
    uncommitted changes to tracked files gets a -dirty suffix."""
    try:
        head = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False
        )
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return "unknown"
    commit = head.stdout.strip()
    if head.returncode != 0 or not re.fullmatch(r"[0-9a-f]{7,40}", commit):
        return "unknown"
    return f"{commit}-dirty" if status.returncode == 0 and status.stdout.strip() else commit
