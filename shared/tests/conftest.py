"""Test configuration for shared modules.

Adds repo root to sys.path so ``from shared.*`` imports work directly
now that ``shared/__init__.py`` uses PEP 562 lazy exports.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
