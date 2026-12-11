import MDAnalysis as mda
import pytest
from MDAnalysis.lib.distances import calc_angles, calc_bonds, calc_dihedrals
from MDAnalysisTests.datafiles import DCD, PSF
from numpy.testing import assert_allclose

from openfe_analysis.restraints import BoreschRestraintAnalysis


@pytest.fixture
def mda_universe():
    return mda.Universe(PSF, DCD)


class TestBoreschRestraintAnalysis:
    def test_matches_direct_mda_calls(self, mda_universe):
        atoms = mda_universe.atoms[[10, 20, 30, 40, 50, 60]]
        result = BoreschRestraintAnalysis(atoms).run(step=25)

        expected = {
            "r_aA": [],
            "theta_A": [],
            "theta_B": [],
            "phi_A": [],
            "phi_B": [],
            "phi_C": [],
        }
        for _ in mda_universe.trajectory[::25]:
            box = atoms.dimensions
            expected["r_aA"].append(calc_bonds(atoms[0].position, atoms[3].position, box=box))
            expected["theta_A"].append(
                calc_angles(atoms[1].position, atoms[0].position, atoms[3].position, box=box)
            )
            expected["theta_B"].append(
                calc_angles(atoms[0].position, atoms[3].position, atoms[4].position, box=box)
            )
            expected["phi_A"].append(
                calc_dihedrals(
                    atoms[2].position,
                    atoms[1].position,
                    atoms[0].position,
                    atoms[3].position,
                    box=box,
                )
            )
            expected["phi_B"].append(
                calc_dihedrals(
                    atoms[1].position,
                    atoms[0].position,
                    atoms[3].position,
                    atoms[4].position,
                    box=box,
                )
            )
            expected["phi_C"].append(
                calc_dihedrals(
                    atoms[0].position,
                    atoms[3].position,
                    atoms[4].position,
                    atoms[5].position,
                    box=box,
                )
            )

        assert_allclose(result.results.r_aA, expected["r_aA"])
        assert_allclose(result.results.theta_A, expected["theta_A"])
        assert_allclose(result.results.theta_B, expected["theta_B"])
        assert_allclose(result.results.phi_A, expected["phi_A"])
        assert_allclose(result.results.phi_B, expected["phi_B"])
        assert_allclose(result.results.phi_C, expected["phi_C"])

    @pytest.mark.parametrize("n_atoms", [5, 7])
    def test_raises_on_wrong_atom_count(self, mda_universe, n_atoms):
        with pytest.raises(ValueError, match="exactly 6 atoms"):
            BoreschRestraintAnalysis(mda_universe.atoms[:n_atoms])
