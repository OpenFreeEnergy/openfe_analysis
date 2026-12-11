# This code is part of OpenFE and is licensed under the MIT license.
# For details, see https://github.com/OpenFreeEnergy/openfe
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.artist import Artist
from matplotlib.figure import Figure


def plot_2D_rmsd(data: list[np.ndarray] | list[list[float]], vmax: float = 5.0) -> plt.Figure:
    """Plots 2D RMSD for many states

    Parameters
    ----------
    data : list[np.ndarray] | list[list[float]]
      for each state, the 2D RMSD
    vmax : float, optional
      the value to consider "high" in the colourmap to flag bad values,
      defaults to 5.0 (A)

    Returns
    -------
    matplotlib Figure
    """
    twod_rmsd_arrs = []
    for state in data:
        # unpack 2D RMSD data
        # we store N(N-1)//2 values, so find N then make symmetric array
        N = int((1 + np.sqrt(8 * len(state) + 1)) / 2)
        arr = np.zeros((N, N))
        arr[np.triu_indices_from(arr, k=1)] = state
        arr += arr.T

        twod_rmsd_arrs.append(arr)

    nplots = len(data) + 1  # + colorbar

    # plot on 4 x n grid
    nrows = nplots // 4 + (1 if nplots % 4 else 0)

    fig, axes = plt.subplots(nrows, 4)

    for i, (arr, ax) in enumerate(zip(twod_rmsd_arrs, axes.flatten())):
        ax.imshow(arr, vmin=0, vmax=vmax, cmap=plt.get_cmap("cividis"))
        ax.axis("off")  # turn off ticks/labels
        ax.set_title(f"State {i}")

    # turn off unused axes between the last plot and the colorbar
    for i in range(len(twod_rmsd_arrs), len(axes.flatten()) - 1):
        axes.flatten()[i].set_axis_off()

    plt.colorbar(
        axes.flatten()[0].images[0],
        cax=axes.flatten()[-1],
        label=r"RMSD scale ($\AA$)",
        orientation="horizontal",
    )

    fig.suptitle("Protein 2D RMSD")
    fig.tight_layout()

    return fig


def _plot_timeseries(
    time: list[float],
    data: list[np.ndarray],
    ylabel: str,
    title: str,
) -> plt.Figure:
    """
    Plot a per-state timeseries quantity.

    Parameters
    ----------
    time : list[float]
        Time values in picoseconds.
    data : list[np.ndarray]
        Per-state timeseries data.
    ylabel : str
        Label for the y-axis.
    title : str
        Title of the plot.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, ax = plt.subplots()
    for i, s in enumerate(data):
        ax.plot(time, s, label=f"State {i}")
    ax.legend(loc="upper left")
    ax.set_xlabel("Time (ps)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    return fig


def plot_ligand_COM_drift(time: list[float], data: list[np.ndarray]) -> plt.Figure:
    """
    Plot ligand center-of-mass drift over time for each thermodynamic state.

    Parameters
    ----------
    time : list[float]
        Time values in picoseconds.
    data : list[np.ndarray]
        Per-state ligand COM drift.

    Returns
    -------
    matplotlib.figure.Figure
    """
    return _plot_timeseries(
        time,
        data,
        ylabel=r"Distance ($\AA$)",
        title="Ligand COM drift",
    )


def plot_ligand_RMSD(time: list[float], data: list[np.ndarray]) -> plt.Figure:
    """
    Plot ligand RMSD over time for each thermodynamic state.

    Parameters
    ----------
    time : list[float]
        Time values in picoseconds.
    data : list[np.ndarray]
        Per-state ligand RMSD.

    Returns
    -------
    matplotlib.figure.Figure
    """
    return _plot_timeseries(
        time,
        data,
        ylabel=r"RMSD ($\AA$)",
        title="Ligand RMSD",
    )


def _wrap_dihedral(values: npt.ArrayLike, reference: float) -> np.ndarray:
    """
    Shift dihedrals by multiples of 2 pi so they lie within pi of ``reference``.

    This stops a dihedral fluctuating around +/- pi from appearing to jump
    between the two ends of the (-pi, pi] range.
    """
    values = np.asarray(values)
    return reference + (values - reference + np.pi) % (2 * np.pi) - np.pi


def plot_boresch_restraint(
    time_ps: npt.ArrayLike,
    restraint_data: Mapping[str, Sequence[npt.ArrayLike]],
    reference_values: Mapping[str, float] | None = None,
    *,
    windows: list[int] | None = None,
    window_labels: list[str] | None = None,
) -> Figure:
    """
    Plot Boresch restraint analysis results for selected lambda windows.

    Parameters
    ----------
    time_ps : ArrayLike
        Time in picoseconds of the analysed frames, shared by all windows.
    restraint_data : Mapping[str, Sequence[ArrayLike]]
        The ``BoreschRestraintAnalysis`` results, keyed by ``r_aA``,
        ``theta_A``, ``theta_B``, ``phi_A``, ``phi_B`` and ``phi_C``.
        Each value is a sequence with one time series per lambda window.
        Distances are in Å, angles and dihedrals in radians.
    reference_values : Mapping[str, float] | None
        Equilibrium restraint values, keyed by the same quantities as
        ``restraint_data`` and expressed in the same units.
        Reference values are drawn as dashed horizontal lines, and
        dihedrals with a reference value are shifted by multiples of
        2 pi to lie within pi of it.
    windows : list[int] | None
        Lambda window indices to plot (negative indices count from the
        end). Defaults to the first and last window.
    window_labels : list[str] | None
        Legend labels, one per entry of ``windows``.
        Defaults to ``lambda_{index}``, using non-negative indices.

    Returns
    -------
    matplotlib.figure.Figure
        Figure containing the six restraint time-series plots.
        Time is plotted in nanoseconds, and angles and dihedrals in degrees.

    Raises
    ------
    ValueError
        If ``restraint_data`` is missing a quantity, contains no windows, or
        has a different number of windows for different quantities,
        ``windows`` is empty, contains out-of-range indices or duplicates,
        ``window_labels`` contains duplicates or does not match ``windows``
        in length, or ``reference_values`` contains unknown keys.
    TypeError
        If ``windows`` contains non-integer entries.
    """
    quantities = {
        "r_aA": r"$r_{aA}$ (H0-G0) [Å]",
        "theta_A": r"$\theta_A$ (H1-H0-G0) [°]",
        "theta_B": r"$\theta_B$ (H0-G0-G1) [°]",
        "phi_A": r"$\phi_A$ (H2-H1-H0-G0) [°]",
        "phi_B": r"$\phi_B$ (H1-H0-G0-G1) [°]",
        "phi_C": r"$\phi_C$ (H0-G0-G1-G2) [°]",
    }
    dihedrals = {"phi_A", "phi_B", "phi_C"}

    missing = quantities.keys() - restraint_data.keys()

    if missing:
        raise ValueError(f"restraint_data is missing keys: {sorted(missing)}")

    n_windows_per_key = {key: len(restraint_data[key]) for key in quantities}
    if len(set(n_windows_per_key.values())) != 1:
        raise ValueError(
            "All restraint_data entries must have the same number of windows, "
            f"got {n_windows_per_key}"
        )

    n_windows = len(restraint_data["r_aA"])
    if not n_windows:
        raise ValueError("restraint_data contains no windows")

    if windows is None:
        windows = [0, n_windows - 1] if n_windows > 1 else [0]

    if len(windows) == 0:
        raise ValueError("At least one window must be selected")

    if not all(isinstance(w, (int, np.integer)) for w in windows):
        raise TypeError(f"windows must contain integers, got {windows}")

    if any(not -n_windows <= w < n_windows for w in windows):
        raise ValueError(
            f"Window indices must be in [-{n_windows}, {n_windows - 1}], got {windows}"
        )

    # Convert negative indices to their non-negative equivalents in
    # [0, n_windows - 1] (e.g. -1 -> n_windows - 1), so that duplicates such as
    # [0, -n_windows] are caught and default labels use the actual window index.
    windows = [w % n_windows for w in windows]
    if len(set(windows)) != len(windows):
        raise ValueError(f"windows must not contain duplicates, got {windows}")

    if window_labels is None:
        window_labels = [f"lambda_{w}" for w in windows]
    elif isinstance(window_labels, str):
        raise ValueError("window_labels must be a list of labels, not a single string")
    elif len(window_labels) != len(windows):
        raise ValueError("window_labels must match windows in length")
    elif len(set(window_labels)) != len(window_labels):
        raise ValueError(f"window_labels must be unique, got {window_labels}")

    reference_values = reference_values or {}
    unknown = reference_values.keys() - quantities.keys()
    if unknown:
        raise ValueError(f"Unknown keys in reference_values: {sorted(unknown)}")

    time_ns = np.asarray(time_ps) / 1000

    fig, axes = plt.subplots(2, 3, figsize=(9, 4.5), sharex=True, layout="constrained")

    window_handles: list[Artist] = []
    reference_handle: Artist | None = None

    for ax, (key, y_label) in zip(axes.flat, quantities.items()):
        reference = reference_values.get(key)

        for window, label in zip(windows, window_labels):
            values = np.asarray(restraint_data[key][window])

            if key in dihedrals and reference is not None:
                values = _wrap_dihedral(values, reference)

            if key != "r_aA":
                values = np.degrees(values)
            (line,) = ax.plot(time_ns, values, label=label)
            if key == "r_aA":
                window_handles.append(line)

        if reference is not None:
            if key != "r_aA":
                reference = np.degrees(reference)
            reference_handle = ax.axhline(
                reference, linestyle="--", color="black", label="Reference"
            )

        ax.set_ylabel(y_label)

    for ax in axes[-1]:
        ax.set_xlabel("Time [ns]")

    handles = [*window_handles]
    labels = [*window_labels]
    if reference_handle is not None:
        handles.append(reference_handle)
        labels.append("Reference")

    fig.legend(
        handles=handles,
        labels=labels,
        loc="outside lower center",
        ncols=min(len(handles), 4),
        frameon=False,
    )

    return fig
