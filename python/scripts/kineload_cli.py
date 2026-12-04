"""Repository convenience launcher; the installable entry point is `kineload`."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "packages/kineload/src"))
from kineload.cli import main

raise SystemExit(main())
