import MDAnalysis as mda
import numpy as np
import prolif as plf
import pytest
from MDAnalysis.core.groups import UpdatingAtomGroup
from rdkit.Chem import Lipinski

from openfe_analysis.prolif import ProLIFAnalysis
from openfe_analysis.reader import FEReader
from openfe_analysis.utils.universe_utils import select_state_atoms


@pytest.fixture
def universe(simulation_skipped_nc, hybrid_system_skipped_pdb):
    """Skipped-simulation Universe (FEReader) for the ProLIF tests."""
    u = mda.Universe(hybrid_system_skipped_pdb, simulation_skipped_nc, format=FEReader, index=0)
    yield u
    u.trajectory.close()


@pytest.fixture
def ligand_ag(universe):
    """
    The ligand AtomGroup (resname UNK), end state A only: the hybrid ligand
    holds both end states, so its bond orders could not be inferred.
    """
    return universe.select_atoms("resname UNK") & select_state_atoms(universe, "A")


def test_prolifanalysis_runs_vdwcontact(universe, ligand_ag):
    """
    Test for identification of interactions
    """
    analysis = ProLIFAnalysis(universe, ligand_ag, interactions=["VdWContact"], guess_bonds=True)
    analysis.run(stop=5, step=1, n_jobs=1, progress=False)

    df = analysis.to_dataframe(dtype=np.uint8)
    assert df.shape[0] == 5
    # only VdWContact was requested
    assert set(df.columns.get_level_values("interaction")) == {"VdWContact"}
    assert hasattr(analysis.fp, "ifp")
    assert len(analysis.fp.ifp) == 5

    assert analysis.ifp is analysis.fp.ifp
    assert len(analysis.ifp) == 5

    # Ensure there is at least one detected interaction across all processed frames
    assert sum(len(v) for v in analysis.fp.ifp.values()) > 0


def test_run_slice_sets_frames_times_nframes(universe, ligand_ag):
    """run() slicing should set frames, n_frames and times consistently."""
    analysis = ProLIFAnalysis(universe, ligand_ag, interactions=["VdWContact"])
    analysis.run(start=0, stop=5, step=2, n_jobs=1, progress=False)

    assert list(analysis.frames) == [0, 2, 4]
    assert analysis.n_frames == 3
    assert analysis.times is not None
    assert len(analysis.times) == 3
    np.testing.assert_allclose(analysis.times, analysis.frames * universe.trajectory.dt)

    # pocket is a static selection (not updating) over the analysed frames
    assert not isinstance(analysis.protein_ag, UpdatingAtomGroup)
    assert analysis.protein_ag.n_atoms > 0


@pytest.mark.parametrize("n_jobs", [2, None])
def test_run_parallel_matches_serial(universe, ligand_ag, n_jobs, monkeypatch):
    """Parallel runs (n_jobs > 1 or None) give the same fingerprint as a serial run."""
    # n_jobs=None uses all cores in ProLIF; cap it at 2 workers for the test
    monkeypatch.setenv("PROLIF_N_JOBS", "2")

    serial = ProLIFAnalysis(universe, ligand_ag, interactions=["VdWContact"])
    serial.run(stop=4, n_jobs=1, progress=False)

    parallel = ProLIFAnalysis(universe, ligand_ag, interactions=["VdWContact"])
    parallel.run(stop=4, n_jobs=n_jobs, progress=False)

    assert len(parallel.ifp) == 4
    df_serial = serial.to_dataframe().sort_index().sort_index(axis=1)
    df_parallel = parallel.to_dataframe().sort_index().sort_index(axis=1)
    assert df_parallel.equals(df_serial)


def test_guess_bonds_enables_protein_chemistry(universe, ligand_ag):
    """
    Test for protein connectivity
    """
    analysis = ProLIFAnalysis(universe, ligand_ag, interactions=["VdWContact"], guess_bonds=True)
    analysis.run(stop=1, n_jobs=1, progress=False)

    # pick a residue from the pocket and check it has connectivity in RDKit
    universe.trajectory[0]
    res_atoms = analysis.protein_ag.residues[0].atoms
    res_mol = res_atoms.convert_to("RDKIT", implicit_hydrogens=False)
    assert res_mol.GetNumBonds() > 0

    # ensure the protein donors/acceptors exist
    prot_mol = analysis.protein_ag.convert_to("RDKIT", implicit_hydrogens=False)
    assert Lipinski.NumHDonors(prot_mol) + Lipinski.NumHAcceptors(prot_mol) > 0


def test_prolifanalysis_accepts_all_keyword(universe, ligand_ag):
    """
    The string "all" should track every available ProLIF interaction
    (bridged included), except WaterBridge which is dropped when the
    system has no water.
    """
    with pytest.warns(UserWarning, match="WaterBridge selected"):
        analysis = ProLIFAnalysis(universe, ligand_ag, interactions="all", guess_bonds=True)

    available = set(plf.Fingerprint.list_available(show_bridged=True))
    # this test system has no water, so WaterBridge is dropped
    assert set(analysis.fp.interactions) == available - {"WaterBridge"}


def test_default_interactions_are_prolif_defaults(universe, ligand_ag):
    """interactions=None should track ProLIF's DEFAULT_INTERACTIONS."""
    analysis = ProLIFAnalysis(universe, ligand_ag, interactions=None)

    expected = {
        "Hydrophobic",
        "HBDonor",
        "HBAcceptor",
        "PiStacking",
        "Anionic",
        "Cationic",
        "CationPi",
        "PiCation",
        "VdWContact",
    }
    assert set(analysis.fp.interactions) == expected


def test_waterbridge_empty_selection_warns_and_raises(universe, ligand_ag, monkeypatch):
    """
    Selecting only WaterBridge in a water-free system should warn and then
    raise an error about missing interactions.
    """
    original_select_atoms = universe.select_atoms

    def patched_select_atoms(selection, *args, **kwargs):
        if selection == "water":
            return universe.atoms[[]]
        return original_select_atoms(selection, *args, **kwargs)

    monkeypatch.setattr(universe, "select_atoms", patched_select_atoms)

    with pytest.warns(UserWarning, match="WaterBridge selected"):
        with pytest.raises(ValueError, match="No interactions left"):
            ProLIFAnalysis(
                universe,
                ligand_ag,
                interactions=["WaterBridge"],
                guess_bonds=True,
            )


def test_waterbridge_with_water_sets_parameters(ox2_solvated_complex_pdb):
    """WaterBridge with waters present (SPC) is configured and detected."""
    u = mda.Universe(ox2_solvated_complex_pdb)
    ligand_ag = u.select_atoms("resname UNK")

    analysis = ProLIFAnalysis(
        u,
        ligand_ag,
        interactions=["WaterBridge"],
        guess_bonds=True,
        water_selection="resname SPC",
    )

    # WaterBridge is a bridged interaction, so ProLIF tracks it separately
    assert not analysis.fp.interactions
    assert set(analysis.fp.bridged_interactions) == {"WaterBridge"}
    assert analysis._parameters is not None
    assert "WaterBridge" in analysis._parameters

    analysis.run(n_jobs=1, progress=False)
    df = analysis.to_dataframe()
    assert set(df.columns.get_level_values("interaction")) == {"WaterBridge"}


def test_guess_bonds_false_skips_guessing(universe, ligand_ag):
    """guess_bonds=False should not add bonds (leaves the ligand untouched)."""
    n_bonds_before = len(ligand_ag.bonds)

    analysis = ProLIFAnalysis(universe, ligand_ag, interactions=["VdWContact"], guess_bonds=False)

    assert analysis.fp is not None
    # guessing was skipped, so no bonds were added to the ligand
    assert len(analysis.ligand_ag.bonds) == n_bonds_before
