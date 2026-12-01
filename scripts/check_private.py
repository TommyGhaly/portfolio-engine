#!/usr/bin/env python3
"""Pre-commit privacy check: refuse to commit account files or anything that
looks like an account number, credential, or token.

Install once:   python scripts/check_private.py --install
Runs on:        every `git commit` (staged files only)
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

BLOCKED_PATHS = [
    re.compile(r"(^|/)config(\.[^/]+)?\.yaml$"),   # real config (example is allowed below)
    re.compile(r"(^|/)targets[^/]*\.yaml$"),
    re.compile(r"(^|/)holdings[^/]*\.yaml$"),
    re.compile(r"(^|/)logs/"),
    re.compile(r"\.jsonl$"),
    re.compile(r"(^|/)\.env"),
    re.compile(r"(^|/)HALT$"),
    re.compile(r"\.(pem|key)$"),
]
ALLOWED_PATHS = {"config.example.yaml", "holdings.example.yaml"}

PATTERNS = {
    "IBKR account id": re.compile(r"\b(?:U|DU|F|DF)\d{6,8}\b"),
    "account field filled in": re.compile(r"^\s*account:\s*['\"]?[A-Za-z0-9]{5,}", re.M),
    "GitHub token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),
    "API key assignment": re.compile(r"(?i)(api[_-]?key|secret|password|token)\s*[:=]\s*['\"][^'\"\s]{8,}"),
    "routing/account number": re.compile(r"(?i)(routing|account)\s*(number|no\.?|#)\s*[:=]?\s*\d{6,}"),
    "card number": re.compile(r"\b(?:\d[ -]?){15,16}\b"),
}


def staged() -> list[str]:
    out = subprocess.run(["git", "diff", "--cached", "--name-only", "--diff-filter=ACM"],
                         capture_output=True, text=True, check=True).stdout
    return [p for p in out.splitlines() if p]


def check(paths: list[str]) -> list[str]:
    problems = []
    for p in paths:
        if p not in ALLOWED_PATHS and any(r.search(p) for r in BLOCKED_PATHS):
            problems.append(f"{p}: private file type, must not be committed")
            continue
        if p.endswith(("check_private.py",)) or p.startswith("tests/"):
            continue
        try:
            text = subprocess.run(["git", "show", f":{p}"], capture_output=True, text=True).stdout
        except Exception:
            continue
        for label, rx in PATTERNS.items():
            if rx.search(text):
                problems.append(f"{p}: looks like it contains a {label}")
    return problems


def install() -> None:
    hook = Path(".git/hooks/pre-commit")
    hook.write_text("#!/bin/sh\nexec python3 scripts/check_private.py\n")
    hook.chmod(0o755)
    print(f"Installed {hook}")


if __name__ == "__main__":
    if "--install" in sys.argv:
        install()
        sys.exit(0)
    issues = check(staged())
    if issues:
        print("Commit blocked by privacy check:\n  " + "\n  ".join(issues), file=sys.stderr)
        sys.exit(1)
