#!/usr/bin/env python3
"""Generate synthetic transactions with injected fraud archetypes."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from bgi.data.synthetic import main  # noqa: E402

if __name__ == "__main__":
    main()
