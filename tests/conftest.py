"""Shared test fixtures for viva-pde-particle."""
from __future__ import annotations

import pytest

import viva_smoldyn


@pytest.fixture
def hybrid_smoldyn():
    """Skip a test unless the installed Smoldyn exposes the hybrid (field-coupled)
    API that ``SmoldynHybridProcess`` needs at run time.

    The capability check is owned by viva-smoldyn (``hybrid_available()``), so the
    light ``uv`` install — which resolves stock PyPI ``smoldyn`` without the
    vcell/pyhybrid fork's ``HybridGrid`` — skips the hybrid co-simulation tests
    rather than failing with ``AttributeError``. It is a runtime capability probe,
    so the full engine (pixi) environment, which builds the fork, still runs them.
    """
    if not viva_smoldyn.hybrid_available():
        pytest.skip("Smoldyn hybrid API (HybridGrid) unavailable; needs the vcell/pyhybrid fork")
