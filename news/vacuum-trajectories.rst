**Added:**

* <news item>

**Changed:**

* <news item>

**Deprecated:**

* <news item>

**Removed:**

* <news item>

**Fixed:**

* ``FEReader`` and ``openfe_analysis.utils.multistate._get_unitcell`` now handle non-periodic (vacuum) trajectories without a ``box_vectors`` variable. ``FEReader`` checks periodicity once during initialization (exposed via the ``is_periodic`` property) and skips unit cell lookups when the trajectory is non-periodic, setting ``ts.dimensions`` to ``None`` (addresses `Issue #126 <https://github.com/OpenFreeEnergy/openfe_analysis/issues/126>`_).

**Security:**

* <news item>
