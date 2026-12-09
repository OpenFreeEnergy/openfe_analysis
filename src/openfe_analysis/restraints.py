import MDAnalysis as mda
import numpy as np
from MDAnalysis.analysis.base import AnalysisBase


class BoreschRestraintAnalysis(AnalysisBase):
    """
    Boresch restraint geometry (distance, 2 angles, 3 dihedrals) time series.

    Parameters
    ----------
    atomgroup : mda.AtomGroup
        Exactly 6 atoms, ordered [H0, H1, H2, G0, G1, G2] (host atoms then
        guest atoms), matching the atom ordering used by
        ``openfe.protocols.restraint_utils.geometry.boresch``.

    Attributes
    ----------
    results.r_aA : numpy.ndarray
        H0-G0 distance per frame, in Å.
    results.theta_A : numpy.ndarray
        H1-H0-G0 angle per frame, in radians.
    results.theta_B : numpy.ndarray
        H0-G0-G1 angle per frame, in radians.
    results.phi_A : numpy.ndarray
        H2-H1-H0-G0 dihedral per frame, in radians, in (-pi, pi].
    results.phi_B : numpy.ndarray
        H1-H0-G0-G1 dihedral per frame, in radians, in (-pi, pi].
    results.phi_C : numpy.ndarray
        H0-G0-G1-G2 dihedral per frame, in radians, in (-pi, pi].

    Raises
    ------
    ValueError
        If ``atomgroup`` does not contain exactly 6 atoms.

    Notes
    -----
    Results follow the naming of ``openfe``'s ``BoreschRestraintGeometry``,
    without the ``0`` suffix that marks equilibrium values there (e.g. ``r_aA`` for
    ``r_aA0``). Units match those returned by MDAnalysis's
    ``calc_bonds``/``calc_angles``/``calc_dihedrals``.

    .. versionadded:: 0.6.0

    .. versionchanged:: 0.7.0
       Results renamed to follow ``BoreschRestraintGeometry``: ``bond``,
       ``angle1``, ``angle2``, ``dihedral1``, ``dihedral2`` and ``dihedral3``
       are now ``r_aA``, ``theta_A``, ``theta_B``, ``phi_A``, ``phi_B`` and
       ``phi_C``.
    """

    _analysis_algorithm_is_parallelizable = False

    def __init__(self, atomgroup: mda.AtomGroup, **kwargs):
        super().__init__(atomgroup.universe.trajectory, **kwargs)
        if len(atomgroup) != 6:
            raise ValueError(
                f"atomgroup must contain exactly 6 atoms (3 host + 3 guest), got {len(atomgroup)}."
            )
        self._ag = atomgroup

    def _prepare(self) -> None:
        self.results.r_aA = np.zeros(self.n_frames, dtype=np.float64)
        self.results.theta_A = np.zeros(self.n_frames, dtype=np.float64)
        self.results.theta_B = np.zeros(self.n_frames, dtype=np.float64)
        self.results.phi_A = np.zeros(self.n_frames, dtype=np.float64)
        self.results.phi_B = np.zeros(self.n_frames, dtype=np.float64)
        self.results.phi_C = np.zeros(self.n_frames, dtype=np.float64)

    def _single_frame(self) -> None:
        atoms = self._ag.atoms
        box = self._ag.dimensions

        self.results.r_aA[self._frame_index] = mda.lib.distances.calc_bonds(
            atoms[0].position,
            atoms[3].position,
            box=box,
        )

        self.results.theta_A[self._frame_index] = mda.lib.distances.calc_angles(
            atoms[1].position,
            atoms[0].position,
            atoms[3].position,
            box=box,
        )
        self.results.theta_B[self._frame_index] = mda.lib.distances.calc_angles(
            atoms[0].position,
            atoms[3].position,
            atoms[4].position,
            box=box,
        )

        self.results.phi_A[self._frame_index] = mda.lib.distances.calc_dihedrals(
            atoms[2].position,
            atoms[1].position,
            atoms[0].position,
            atoms[3].position,
            box=box,
        )
        self.results.phi_B[self._frame_index] = mda.lib.distances.calc_dihedrals(
            atoms[1].position,
            atoms[0].position,
            atoms[3].position,
            atoms[4].position,
            box=box,
        )
        self.results.phi_C[self._frame_index] = mda.lib.distances.calc_dihedrals(
            atoms[0].position,
            atoms[3].position,
            atoms[4].position,
            atoms[5].position,
            box=box,
        )
