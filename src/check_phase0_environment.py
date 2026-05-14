#!/usr/bin/env python3

from __future__ import annotations

import importlib
import platform
import sys
from pathlib import Path

REQUIRED_PACKAGES = [
    "numpy",
    "pandas",
    "pyarrow",
    "yfinance",
    "sklearn",
    "joblib",
    "tqdm",
    "yaml",
    "matplotlib",
]

REQUIRED_DIRS = [
    "configs",
    "src",
    "src/data",
    "src/features",
    "src/labels",
    "src/models",
    "src/evaluation",
    "src/refine",
    "src/reports",
    "data/raw",
    "data/processed",
    "data/prices",
    "data/features",
    "data/labels",
    "data/predictions",
    "models/general",
    "models/refine",
    "reports",
    "logs",
    "checkpoints",
]

def main() -> None:
    print("=== Phase 0 Environment Check ===")
    print(f"Python executable: {sys.executable}")
    print(f"Python version   : {sys.version}")
    print(f"Platform         : {platform.platform()}")
    print()

    print("Checking packages...")
    missing = []
    for pkg in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(pkg)
            version = getattr(mod, "__version__", "version_unknown")
            print(f"  OK  {pkg:12s} {version}")
        except Exception as e:
            print(f"  BAD {pkg:12s} {e}")
            missing.append(pkg)

    print()
    print("Checking folders...")
    missing_dirs = []
    for d in REQUIRED_DIRS:
        p = Path(d)
        if p.exists():
            print(f"  OK  {d}")
        else:
            print(f"  BAD {d}")
            missing_dirs.append(d)

    print()
    cfg = Path("configs/project_config.yaml")
    if cfg.exists():
        print(f"Config found: {cfg}")
    else:
        print(f"Config missing: {cfg}")
        missing_dirs.append(str(cfg))

    if missing or missing_dirs:
        print()
        print("PHASE0_STATUS=FAILED")
        print("Missing packages:", missing)
        print("Missing dirs/files:", missing_dirs)
        raise SystemExit(1)

    out = Path("checkpoints/CHECKPOINT_00_PHASE0_ENV_OK.txt")
    out.write_text(
        "Phase 0 environment check passed.\n"
        f"Python executable: {sys.executable}\n"
        f"Python version: {sys.version}\n",
        encoding="utf-8",
    )

    print()
    print("PHASE0_STATUS=OK")
    print(f"Checkpoint written: {out}")

if __name__ == "__main__":
    main()
