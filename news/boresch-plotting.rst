**Added:**

* Added ``plot_boresch_restraint`` to ``openfe_analysis.utils.plotting``, which plots the ``BoreschRestraintAnalysis`` time series for selected lambda windows against the equilibrium reference values. Angles and dihedrals are plotted in degrees, and dihedrals are shifted by multiples of 360° to lie within 180° of their reference value (`PR #135 <https://github.com/OpenFreeEnergy/openfe_analysis/pull/135>`_).

**Changed:**

* ``BoreschRestraintAnalysis`` results are renamed to match the naming of ``openfe``'s ``BoreschRestraintGeometry``: ``bond``, ``angle1``, ``angle2``, ``dihedral1``, ``dihedral2`` and ``dihedral3`` are now ``r_aA``, ``theta_A``, ``theta_B``, ``phi_A``, ``phi_B`` and ``phi_C`` respectively (`PR #135 <https://github.com/OpenFreeEnergy/openfe_analysis/pull/135>`_).

**Deprecated:**

* <news item>

**Removed:**

* <news item>

**Fixed:**

* <news item>

**Security:**

* <news item>
