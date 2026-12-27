import MDAnalysis as mda
import netCDF4 as nc
import numpy as np
import pytest
from numpy.testing import assert_allclose

from openfe_analysis.reader import FEReader, _determine_iteration_dt, _determine_position_indices


def test_determine_dt(tmp_path, mcmc_serialized):
    file_path = tmp_path / "foo.nc"
    # create a fake dataset with a fake mcmc move group
    with nc.Dataset(file_path, "w", format="NETCDF3_64BIT_OFFSET") as ds:
        ds.groups["mcmc_moves"] = {"move0": [mcmc_serialized]}

        assert _determine_iteration_dt(ds) == 2.5


def test_determine_dt_keyerror(tmp_path, mcmc_serialized):
    file_path = tmp_path / "foo.nc"
    # create a fake dataset with fake mcmc move without timestep
    with nc.Dataset(file_path, "w", format="NETCDF3_64BIT_OFFSET") as ds:
        ds.groups["mcmc_moves"] = {"move0": [mcmc_serialized[:-51]]}

        with pytest.raises(KeyError, match="`n_steps` or `timestep` are"):
            _ = _determine_iteration_dt(ds)


def test_determine_position_indices_warns_for_old_nc(tmp_path):
    ncfile = tmp_path / "old.nc"

    # Create a minimal NetCDF file with an iteration dimension
    with nc.Dataset(ncfile, "w") as ds:
        ds.createDimension("iteration", 10)
        # IMPORTANT: do NOT set PositionInterval

    # Reopen for reading and test
    with nc.Dataset(ncfile) as ds:
        with pytest.warns(UserWarning, match="This is an older NetCDF file that"):
            indices = _determine_position_indices(ds)

    # Sanity check: should default to every iteration
    assert np.array_equal(indices, np.arange(10))


def test_universe_creation(simulation_nc, hybrid_system_pdb):
    u = mda.Universe(hybrid_system_pdb, simulation_nc, format=FEReader, index=0)

    # Check that a Universe exists
    assert u
    # Test the basics
    assert len(u.atoms) == 4763
    assert len(u.trajectory) == 501
    assert u.trajectory.dt == pytest.approx(1.0)
    for inx, ts in enumerate(u.trajectory):
        assert ts.time == inx
    assert u.trajectory.totaltime == pytest.approx(500)

    # Check the dimensions & positions of the first frame
    # Note: we multipy the positions by 10 since it's stored in nm
    assert_allclose(
        u.atoms[:3].positions,
        np.array(
            [
                [3.0412218, 5.1911503, 0.5535536],
                [3.0970716, 5.1305336, 0.462929],
                [2.9869991, 5.1086277, 0.6692577],
            ]
        )
        * 10,
    )
    assert_allclose(u.dimensions, [78.11549, 78.11549, 78.11549, 60, 60, 90])

    # Now check the second frame
    u.trajectory[1]
    assert u.trajectory.time == pytest.approx(1.0)
    assert_allclose(
        u.atoms[4:7].positions,
        np.array(
            [
                [2.9334116, 5.0555897, 0.6874318],
                [3.0383892, 4.9295105, 0.6182875],
                [3.0504719, 5.2566086, 0.5931664],
            ]
        )
        * 10,
        atol=1e-6,
    )
    assert_allclose(u.dimensions, [78.141495, 78.141495, 78.141495, 60.0, 60.0, 90.0])
    u.trajectory.close()


def test_universe_from_nc_file(simulation_skipped_nc, hybrid_system_skipped_pdb):
    with nc.Dataset(simulation_skipped_nc) as ds:
        u = mda.Universe(hybrid_system_skipped_pdb, ds, format="MultiStateReporter", index=0)

        assert u
        assert len(u.atoms) == 9178
        assert len(u.trajectory) == 51
        assert u.trajectory.dt == pytest.approx(100.0)


def test_universe_creation_noconversion(simulation_skipped_nc, hybrid_system_skipped_pdb):
    u = mda.Universe(
        hybrid_system_skipped_pdb,
        simulation_skipped_nc,
        format=FEReader,
        index=0,
        convert_units=False,
    )
    assert u.trajectory.ts.frame == 0
    assert_allclose(
        u.atoms[:3].positions,
        np.array(
            [
                [7.958488, 2.319872, -0.927927],
                [7.976206, 2.407798, -0.810073],
                [7.981613, 2.526843, -0.828505],
            ]
        ),
        atol=1e-6,
    )
    u.trajectory.close()


def test_fereader_negative_state(simulation_skipped_nc, hybrid_system_skipped_pdb):
    u = mda.Universe(hybrid_system_skipped_pdb, simulation_skipped_nc, format=FEReader, index=-1)

    assert u.trajectory._multistate_index == 10
    u.trajectory.close()


def test_fereader_negative_replica(simulation_skipped_nc, hybrid_system_skipped_pdb):
    u = mda.Universe(
        hybrid_system_skipped_pdb,
        simulation_skipped_nc,
        format=FEReader,
        index=-2,
        index_method="replica",
    )

    assert u.trajectory._multistate_index == 9
    assert u.trajectory._index_method == "replica"
    u.trajectory.close()


@pytest.mark.parametrize("rep_id, state_id", [[None, None], [1, 1]])
def test_fereader_replica_state_id_error(
    simulation_skipped_nc, hybrid_system_skipped_pdb, rep_id, state_id
):
    with pytest.raises(ValueError, match="index_method must be 'state'"):
        _ = mda.Universe(
            hybrid_system_skipped_pdb,
            simulation_skipped_nc,
            format=FEReader,
            index=0,
            index_method="wrong",
        )


def test_simulation_skipped_nc(simulation_skipped_nc, hybrid_system_skipped_pdb):
    from MDAnalysis.transformations import wrap

    u = mda.Universe(
        hybrid_system_skipped_pdb,
        simulation_skipped_nc,
        format=FEReader,
        index=0,
        index_method="replica",
    )

    # Wrap all atoms inside the simulation box
    u.trajectory.add_transformations(wrap(u.atoms))

    assert len(u.trajectory) == 51
    assert u.trajectory.n_frames == 51
    assert u.trajectory.dt == 100
    times = np.arange(0, 5001, 100)
    for inx, ts in enumerate(u.trajectory):
        assert ts.time == times[inx]
        assert np.all(u.atoms.positions > 0)
        assert np.any(u.atoms.positions != 0)
    with pytest.raises(mda.exceptions.NoDataError, match="This Timestep has no velocities"):
        u.atoms.velocities
    u.trajectory.close()


@pytest.fixture
def vacuum_trajectory(tmp_path, mcmc_serialized):
    pdb_path = tmp_path / "vacuum.pdb"
    nc_path = tmp_path / "vacuum.nc"
    pdb_path.write_text(
        "ATOM      1  C1  UNK A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  C2  UNK A   1       1.500   0.000   0.000  1.00  0.00           C\n"
        "ATOM      3  O1  UNK A   1       2.200   1.200   0.000  1.00  0.00           O\n"
        "END\n"
    )
    rng = np.random.default_rng(42)
    positions = rng.normal(loc=0.0, scale=0.2, size=(3, 2, 3, 3)).astype(np.float32)
    positions[1] += 0.5
    positions[2] += 1.0
    state_map = np.array([[0, 1], [1, 0], [0, 1]], dtype=np.int32)

    with nc.Dataset(nc_path, "w", format="NETCDF4") as ds:
        ds.PositionInterval = 1
        ds.createDimension("iteration", 3)
        ds.createDimension("replica", 2)
        ds.createDimension("state", 2)
        ds.createDimension("atom", 3)
        ds.createDimension("spatial", 3)

        pos = ds.createVariable("positions", "f4", ("iteration", "replica", "atom", "spatial"))
        pos.units = "nanometer"
        pos[:] = positions

        states = ds.createVariable("states", "i4", ("iteration", "replica"))
        states[:] = state_map

        mcmc_grp = ds.createGroup("mcmc_moves")
        move0 = mcmc_grp.createVariable("move0", str, ("state",))
        move0[0] = mcmc_serialized
        move0[1] = mcmc_serialized

    return pdb_path, nc_path, positions, state_map


def test_fereader_periodic_is_true(simulation_nc, hybrid_system_pdb):
    u = mda.Universe(hybrid_system_pdb, simulation_nc, format=FEReader, index=0)
    try:
        assert u.trajectory.is_periodic is True
    finally:
        u.trajectory.close()


@pytest.mark.parametrize("index_method", ["state", "replica"])
@pytest.mark.parametrize("convert_units", [True, False])
@pytest.mark.parametrize("from_dataset", [False, True])
def test_fereader_vacuum_trajectory(vacuum_trajectory, index_method, convert_units, from_dataset):
    from unittest.mock import patch

    pdb_path, nc_path, positions, state_map = vacuum_trajectory
    scale = 10.0 if convert_units else 1.0

    with patch("openfe_analysis.reader.multistate._get_unitcell") as mock_get_unitcell:
        if from_dataset:
            ds = nc.Dataset(nc_path, "r")
            u = mda.Universe(
                pdb_path,
                ds,
                format="MultiStateReporter",
                index=0,
                index_method=index_method,
                convert_units=convert_units,
            )
        else:
            ds = None
            u = mda.Universe(
                pdb_path,
                nc_path,
                format=FEReader,
                index=0,
                index_method=index_method,
                convert_units=convert_units,
            )

        try:
            assert u.trajectory.is_periodic is False
            assert len(u.atoms) == 3
            assert len(u.trajectory) == 3
            assert u.trajectory.dt == pytest.approx(2.5)
            for idx, ts in enumerate(u.trajectory):
                assert ts.time == pytest.approx(idx * 2.5)
                assert ts.dimensions is None
                assert u.dimensions is None
                rep = int(np.where(state_map[idx] == 0)[0][0]) if index_method == "state" else 0
                assert_allclose(u.atoms.positions, positions[idx, rep] * scale, atol=1e-6)
            mock_get_unitcell.assert_not_called()
        finally:
            u.trajectory.close()
            if ds is not None:
                ds.close()


def test_fereader_vacuum_structural_analysis(vacuum_trajectory):
    from openfe_analysis.rmsd import LigandCOMDrift, RMSDAnalysis
    from openfe_analysis.transformations import Aligner

    pdb_path, nc_path, _, _ = vacuum_trajectory
    u = mda.Universe(pdb_path, nc_path, format=FEReader, index=0)
    try:
        u.trajectory.add_transformations(Aligner(u.atoms))
        u.transfer_to_memory()
        rmsd_res = RMSDAnalysis(u.atoms).run()
        drift_res = LigandCOMDrift(u.atoms).run()
        assert rmsd_res.results.rmsd.shape == (3,)
        assert rmsd_res.results.rmsd[0] == pytest.approx(0.0)
        assert drift_res.results.com_drift.shape == (3,)
        assert drift_res.results.com_drift[0] == pytest.approx(0.0)
    finally:
        u.trajectory.close()
