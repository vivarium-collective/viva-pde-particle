"""FEniCSx structured-grid reaction-diffusion — now reused from viva-fenics.

The dolfinx Q1 engine (operator assembly + scipy stepping) moved to **viva-fenics**
as :class:`viva_fenics.FenicsxReactionDiffusionProcess` — it is genuine FEniCSx-engine
functionality and belongs in the wrapper, not vendored here. ``FenicsxReactionDiffusion``
is now a thin subclass, kept *defined in this package* so ``build_core``'s own-package
scan still registers ``local:FenicsxReactionDiffusion`` — so every composite, study and
test that addresses it is untouched (identical config, ports and behavior).

``q1_operators`` is re-exported for callers/tests; this workspace's :class:`CartesianGrid`
is duck-compatible with viva-fenics's ``_StructuredGrid`` (same ``origin``/``size``/``num``/
``dim``/``shape``/``num_elements``/``node_index``), and the ``{origin, size, num}`` config
is the identical grid shape the wrapper accepts.
"""
from __future__ import annotations

# viva-fenics requires Python >=3.12 (its dolfinx engine is conda-only), so this
# workspace gates it on ``python_version >= '3.12'`` in pyproject. CI, however,
# also exercises the requires-python floor (3.11), where viva-fenics is correctly
# absent. Importing it unconditionally here would crash *module import* — and with
# it the whole package (processes/__init__ pulls this in) — breaking test
# collection on 3.11 even for the many tests that never touch FEniCSx. So guard
# the import: when viva-fenics is unavailable the package still imports, the
# FEniCSx class is simply not registered (``local:FenicsxReactionDiffusion`` is
# unused on 3.11, where dolfinx cannot run anyway), and the dolfinx-gated engine
# tests skip. When viva-fenics *is* present (3.12), behavior is identical to before.
try:
    from viva_fenics import FenicsxReactionDiffusionProcess
    from viva_fenics.processes.reaction_diffusion import q1_operators  # re-exported for callers/tests
except ModuleNotFoundError:  # pragma: no cover - exercised only on the fenics-less (3.11) CI leg
    FenicsxReactionDiffusionProcess = None
    q1_operators = None

__all__ = ["FenicsxReactionDiffusion", "q1_operators"]


if FenicsxReactionDiffusionProcess is not None:

    class FenicsxReactionDiffusion(FenicsxReactionDiffusionProcess):
        """pde-particle's binding of viva-fenics's structured-grid RD process.

        A thin subclass so the class is defined in this package (keeps the
        ``local:FenicsxReactionDiffusion`` link via build_core's own-package scan), while the
        engine implementation is reused from viva-fenics instead of vendoring dolfinx here.
        """

else:  # pragma: no cover - fenics-less env (Python < 3.12)

    class FenicsxReactionDiffusion:
        """Placeholder when viva-fenics is unavailable (Python < 3.12).

        Not a Process subclass, so build_core's own-package scan skips it; any
        attempt to use it raises a clear error instead of a cryptic ``NoneType``.
        """

        def __init__(self, *args, **kwargs):
            raise ModuleNotFoundError(
                "FenicsxReactionDiffusion requires viva-fenics, which needs Python >=3.12 "
                "(dolfinx is conda-only). Install it on a 3.12+ environment."
            )
