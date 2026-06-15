"""Pytest bootstrap: makes the ``fde_rag`` package importable on a fresh clone.

Its presence at the repo root puts that root on ``sys.path`` (pytest prepends the rootdir's
conftest directory), so ``from fde_rag... import ...`` resolves under the plain
``.venv/bin/pytest`` command from the README and the human-gate checklist, with no
``PYTHONPATH`` and no editable install required.
"""

from __future__ import annotations
