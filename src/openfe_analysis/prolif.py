from __future__ import annotations

import warnings
from typing import Any, Literal, Sequence

import MDAnalysis as mda
import numpy as np
import pandas as pd
import prolif as plf
from prolif.ifp import IFP

from .utils.universe_utils import guess_atomgroup_bonds


class ProLIFAnalysis:
    """
    ProLIF interaction fingerprint analysis for an OpenFEReader Universe.

    Parameters
    ----------
    universe
        MDAnalysis Universe containing topology and trajectory.
    ligand_ag
        mda.AtomGroup representing the ligand. For a hybrid topology, select a
        single end state (e.g. with ``select_state_atoms``), otherwise RDKit
        cannot infer bond orders and charges.
    water_order
        Maximum WaterBridge interaction order (water-water interaction).
        Only used if "WaterBridge" is tracked.
    protein_cutoff
        Distance cutoff in angstrom used to define the protein pocket:
        residues within this distance of the ligand in any analysed frame.
    water_cutoff
        Distance cutoff in angstrom used to define waters considered
        around the ligand/protein pocket.
    interactions
        Which interactions to track:
          - None: ProLIF defaults (Hydrophobic, HBDonor, HBAcceptor,
            PiStacking, Anionic, Cationic, CationPi, PiCation, VdWContact);
            see ProLIF's ``DEFAULT_INTERACTIONS``:
            https://github.com/chemosim-lab/ProLIF/blob/6d993eb1b54cd20cc160461dba1ee5e775cb4037/prolif/fingerprint.py#L97
          - "all": every available interaction, including bridged ones
            (e.g. WaterBridge)
          - Sequence[str]: explicit list like ["VdWContact", "HBDonor"]
    guess_bonds
        If True, guess bonds for the protein and ligand (and water, when
        WaterBridge is requested) so ProLIF can recognize donors/acceptors
        and bonded hydrogens.
    water_selection
        Selection of water. Defaults to "water"; a custom MDAnalysis
        selection can also be given, e.g. "resname SPC".
    """

    def __init__(
        self,
        universe: mda.Universe,
        ligand_ag: mda.AtomGroup,
        water_order: int = 3,
        protein_cutoff: float = 12.0,
        water_cutoff: float = 8.0,
        interactions: Sequence[str] | Literal["all"] | None = None,
        guess_bonds: bool = True,
        water_selection: str = "water",
    ) -> None:
        self.universe = universe
        self.ligand_ag = ligand_ag
        self.water_order = water_order
        self.water_selection = water_selection

        self.frames: np.ndarray | None = None
        self.times: np.ndarray | None = None
        self.n_frames: int | None = None

        if guess_bonds:
            # Water bonds are only needed when WaterBridge is requested
            wants_water = interactions == "all" or (
                interactions is not None and "WaterBridge" in interactions
            )
            self._guess_prolif_bonds(water=wants_water)

        self.protein_cutoff = protein_cutoff
        # Pocket is selected in run(), over the analysed frames
        self.protein_ag: mda.AtomGroup | None = None
        self._setup_water_selection(protein_cutoff, water_cutoff)

        self.fp = self._build_fingerprint(interactions)

    def _guess_prolif_bonds(self, water: bool = True) -> None:
        """
        Guess bonds for the protein, ligand and (optionally) water in-place so
        RDKit/ProLIF can detect donors/acceptors and bonded hydrogens.
        """
        # Protein: guess on the full protein so any pocket residue later has bonds
        guess_atomgroup_bonds(self.universe.select_atoms("protein"))

        # Ligand: stable group
        guess_atomgroup_bonds(self.ligand_ag)

        # Water: only needed for WaterBridge, and expensive on solvated systems
        if water:
            waters = self.universe.select_atoms(self.water_selection)
            if waters.n_atoms:
                guess_atomgroup_bonds(waters)

    def _setup_water_selection(self, protein_cutoff: float, water_cutoff: float) -> None:
        """
        Build the updating water selection around the ligand and pocket.
        Water moves a lot, so ProLIF recommends updating it every frame.
        """
        self.water_ag = self.universe.select_atoms(
            f"({self.water_selection}) and byres around {water_cutoff} "
            f"(group ligand or (protein and byres around {protein_cutoff} group ligand))",
            ligand=self.ligand_ag,
            updating=True,
        )

    def _select_pocket(self, traj) -> mda.AtomGroup:
        """
        Select the protein residues near the ligand in any of the given frames.
        Static on purpose: ProLIF warns that an updating protein selection
        gives wrong results.
        """
        selection = f"protein and byres around {self.protein_cutoff} group ligand"
        indices: set[int] = set()
        for _ in traj:
            indices.update(self.universe.select_atoms(selection, ligand=self.ligand_ag).ix)
        return self.universe.atoms[sorted(indices)]

    def _build_fingerprint(
        self, interactions: Sequence[str] | Literal["all"] | None
    ) -> plf.Fingerprint:
        """
        Resolve the requested interactions and construct the ProLIF Fingerprint.

        Configures WaterBridge parameters when it is requested and waters are
        present, and drops WaterBridge (with a warning) when they are not.
        """
        available = plf.Fingerprint.list_available(show_bridged=True)

        fp_interactions: list[str] | None
        if interactions is None:
            fp_interactions = None

        elif interactions == "all":
            # Every available interaction, including bridged ones such as
            # WaterBridge (ProLIF's own "all" leaves those out)
            fp_interactions = list(available)

        else:
            fp_interactions = list(interactions)

        self._parameters: dict | None = None
        if fp_interactions is not None and "WaterBridge" in fp_interactions:
            if self.universe.select_atoms(self.water_selection).n_atoms == 0:
                warnings.warn(
                    "WaterBridge selected but the system contains no water; "
                    "removing WaterBridge from the requested interactions.",
                    UserWarning,
                    stacklevel=3,
                )
                fp_interactions = [
                    interaction for interaction in fp_interactions if interaction != "WaterBridge"
                ]
            else:
                self._parameters = {
                    "WaterBridge": {"water": self.water_ag, "order": self.water_order}
                }

        if fp_interactions is None:
            # interactions=None -> ProLIF's own default interaction set
            return plf.Fingerprint(parameters=self._parameters)
        if not fp_interactions:
            raise ValueError("No interactions left to compute a fingerprint.")
        return plf.Fingerprint(
            interactions=fp_interactions,
            parameters=self._parameters,
        )

    def run(
        self,
        *,
        start: int | None = None,
        stop: int | None = None,
        step: int | None = None,
        residues: Literal["all"] | Sequence[str | int] | None = None,
        progress: bool = True,
        n_jobs: int | None = None,
        parallel_strategy: Literal["chunk", "queue"] | None = None,
        converter_kwargs: tuple[dict[str, Any], dict[str, Any]] | None = None,
    ) -> "ProLIFAnalysis":
        """
        Run the fingerprint calculation over a slice of the trajectory.

        Parameters
        ----------
        start, stop, step
            Trajectory slicing parameters.
        residues
            Passed to ProLIF: ``"all"`` to track every residue, or an explicit
            sequence of residue identifiers. If None, ProLIF's default is used
            and interactions with atoms are identified.
        progress
            Show progress bar.
        n_jobs
            Number of workers for parallel execution. ``1`` runs serially; None
            uses ProLIF's default (all CPU cores).
        parallel_strategy
            ProLIF parallel strategy. If None, this wrapper sets:
              - "chunk" for n_jobs=1
              - "queue" otherwise (including n_jobs=None)
        converter_kwargs
            Two dicts: (ligand_kwargs, protein_kwargs) forwarded to the MDAnalysis→RDKit
            converter. If None, we default to:
              - ligand: {"implicit_hydrogens": False}   (bond orders and charges inferred)
              - protein: {"implicit_hydrogens": False}  (use topology bonds)

        Returns
        -------
        self
            Returned for fluent chaining.
        """
        # Due to FEReader trajectory only certain strategies work with the format
        if parallel_strategy is None:
            # avoid ProLIF trying to pickle FEReader/netCDF trajectory to auto-pick strategy
            # n_jobs=None runs in parallel in ProLIF, so only n_jobs=1 is serial
            parallel_strategy = "chunk" if n_jobs == 1 else "queue"

        _slice = slice(start, stop, step)
        traj = self.universe.trajectory[_slice]

        n_total = len(self.universe.trajectory)
        s0, s1, s2 = _slice.indices(n_total)
        self.frames = np.arange(s0, s1, s2, dtype=int)
        self.n_frames = len(self.frames)
        self.times = self.frames * self.universe.trajectory.dt

        self.protein_ag = self._select_pocket(traj)

        if converter_kwargs is None:
            # Ligand keeps MDAnalysis' default inferrer, so aromaticity and charges
            # are available for e.g. PiStacking and ionic interactions
            converter_kwargs = (
                {"implicit_hydrogens": False},  # ligand
                {"implicit_hydrogens": False},  # protein
            )

        self.fp.run(
            traj,
            self.ligand_ag,
            self.protein_ag,
            residues=residues,
            converter_kwargs=converter_kwargs,
            progress=progress,
            n_jobs=n_jobs,
            parallel_strategy=parallel_strategy,
        )

        return self

    @property
    def ifp(self) -> dict[int, IFP] | None:
        """
        Convenience accessor for underlying ProLIF fingerprint results.
        """
        return getattr(self.fp, "ifp", None)

    def to_dataframe(self, **kwargs) -> pd.DataFrame:
        """
        Transform fingerprint results to pd.DataFrame.
        """
        return self.fp.to_dataframe(**kwargs)
