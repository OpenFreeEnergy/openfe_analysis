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

    Raises
    ------
    ValueError
        If ``atomgroup`` does not contain exactly 6 atoms.

    Notes
    -----
    Results follow the naming of ``openfe``'s ``BoreschRestraintGeometry``,
    without the ``0`` suffix that marks equilibrium values there:

    * ``results.r_aA``: H0-G0 distance, in Angstrom
    * ``results.theta_A``: H1-H0-G0 angle, in radians
    * ``results.theta_B``: H0-G0-G1 angle, in radians
    * ``results.phi_A``: H2-H1-H0-G0 dihedral, in radians, in (-pi, pi]
    * ``results.phi_B``: H1-H0-G0-G1 dihedral, in radians, in (-pi, pi]
    * ``results.phi_C``: H0-G0-G1-G2 dihedral, in radians, in (-pi, pi]

    Units match those returned by MDAnalysis's
    ``calc_bonds``/``calc_angles``/``calc_dihedrals``.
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
