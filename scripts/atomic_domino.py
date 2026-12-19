#!/usr/bin/env python3
"""
Portable fcntl.flock wrapper around domino_v52.py for race-free multi-agent /
4-Lane Even-Odd Wavefront parallel Domino tile generation and commits.

Usage (identical arguments to domino_v52.py):
  python3 scripts/atomic_domino.py guide --work ./work_domino --tile T10
  python3 scripts/atomic_domino.py commit --work ./work_domino --tile T10 --raw ./raw.png --max-shift 3
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

try:
    import fcntl
except ImportError:  # Windows fallback
    fcntl = None  # type: ignore[assignment]

try:
    import msvcrt
except ImportError:  # POSIX fallback
    msvcrt = None  # type: ignore[assignment]


def _resolve_lock_dir(argv: list[str]) -> Path:
    for flag in ("--work", "--out", "--out-dir", "--bridge-dir"):
        if flag in argv:
            idx = argv.index(flag)
            if idx + 1 < len(argv):
                p = Path(argv[idx + 1]).expanduser().resolve()
                return p.parent if p.suffix else p
    return Path.cwd()


def main() -> int:
    tool = Path(__file__).resolve().parent / "domino_v52.py"
    if not tool.exists():
        sys.stderr.write(f"[atomic_domino] Missing {tool}\n")
        return 2

    lock_dir = _resolve_lock_dir(sys.argv[1:])
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / ".domino.lock"

    cmd = [sys.executable, str(tool), *sys.argv[1:]]
    if fcntl is not None:
        with open(lock_path, "w") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            try:
                res = subprocess.run(cmd)
            finally:
                fcntl.flock(lf, fcntl.LOCK_UN)
        return res.returncode

    if msvcrt is not None:
        deadline = time.monotonic() + 300.0
        with open(lock_path, "a+b") as lf:
            lf.seek(0, os.SEEK_END)
            if lf.tell() == 0:
                lf.write(b"\0")
                lf.flush()
            while True:
                lf.seek(0)
                try:
                    msvcrt.locking(lf.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"[atomic_domino] Timed out waiting for lock {lock_path}")
                    time.sleep(0.05)
            try:
                res = subprocess.run(cmd)
            finally:
                lf.seek(0)
                msvcrt.locking(lf.fileno(), msvcrt.LK_UNLCK, 1)
        return res.returncode

    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    raise SystemExit(main())
