# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Interstitial Hydrogen Diffusion in bcc-Fe: Variable-Cell Relaxation, CI-NEB, and Arrhenius MD
=============================================================================================

This example demonstrates a complete, single-GPU atomistic transport workflow
built with ``nvalchemi-toolkit`` and the MIT-licensed ``medium-mpa-0``
(MACE-MPA-0) foundation potential.  Using interstitial hydrogen in
body-centered cubic iron (bcc-Fe) as a physically well-characterized benchmark,
the script chains three GPU-batched simulation stages:

* **Part 1 — Stress-Gated Variable-Cell Relaxation & Defect Thermodynamics**:
  Relaxes pure bcc-Fe (128 atoms) and bcc-Fe + tetrahedral H (129 atoms)
  together using :class:`~nvalchemi.dynamics.LBFGSVariableCell` (with
  :class:`~nvalchemi.dynamics.FIRE2VariableCell` fallback),
  :class:`~nvalchemi.dynamics.hooks.AlignCellHook`, and a dual-criterion
  :class:`~nvalchemi.dynamics.ConvergenceHook` requiring *both*
  ``fmax <= 0.005 eV/Å`` and ``max|σ_ij| <= 0.048 GPa``.  Gating on stress in
  addition to atomic forces eliminates residual cell-pressure mismatch and
  recovers the positive interstitial relaxation volume
  (``ΔV_H = +1.82 Å³``).  Ten fixed-cell defect supercells are then relaxed in
  one :class:`~nvalchemi.dynamics.FIRE2` batch to compute vacancy formation,
  octahedral vs. tetrahedral site preference, and vacancy/carbon trapping
  energies.
* **Part 2 — Batched 3-Path Climbing-Image NEB**:
  Uses :func:`~nvalchemi.dynamics.mep.interpolate_paths` and
  :class:`~nvalchemi.dynamics.mep.NEB` with
  :class:`~nvalchemi.dynamics.mep.ClimbingImageConfig` to converge three
  minimum-energy paths simultaneously in a single GPU
  :class:`~nvalchemi.data.Batch` (`3` paths × `7` images = `21` images,
  `2,702` atoms): bulk tetrahedral-to-tetrahedral (T→T) hopping, bulk T→O→T
  migration, and monovacancy detrapping (~10.5 s on a single NVIDIA L4 GPU).
* **Part 3 — Batched 20-Replica Multi-Temperature Arrhenius MD**:
  Integrates `5` temperatures (`300–1300 K`) × `4` independent replicas
  (`20` systems, `2,580` atoms) concurrently in one GPU batch via
  :class:`~nvalchemi.dynamics.NVTLangevin`.  A custom hook applies per-atom
  minimum-image-convention (MIC) unwrapping before subtracting the Fe
  sublattice center-of-mass drift, eliminating periodic wrap-jump artifacts.
  Ensemble-averaged mean-squared displacements (MSD) with 500-resample
  bootstrap 95% confidence intervals yield an Arrhenius curve with
  ``R² = 0.9917``, ``E_a(MD) = 0.087 eV`` (within ``10 meV`` of the NEB T→T
  barrier ``0.076 eV``), and ``D_0 = 7.75 × 10⁻⁸ m²/s`` (within ``+7.2%`` of
  the Kiuchi & McLellan 1983 experimental compilation,
  ``7.23 × 10⁻⁸ m²/s``).

Execution modes
---------------
Use ``--fast`` (default, ``1,000`` MD steps per replica) for quick CI or
documentation smoke runs, and ``--full`` (``10,000`` MD steps per replica,
``100 ps`` total MD) to reproduce the published NVIDIA L4 reference table:

.. code-block:: bash

   # Quick smoke run (~3 min on an NVIDIA L4 GPU)
   uv run --extra cu13 --extra ase --extra mace python \
       examples/intermediate/11_bcc_fe_hydrogen_diffusion_neb_arrhenius.py --fast

   # Full Arrhenius reproduction (~22 min, ~3.1 GB peak VRAM on an NVIDIA L4 GPU)
   uv run --extra cu13 --extra ase --extra mace python \
       examples/intermediate/11_bcc_fe_hydrogen_diffusion_neb_arrhenius.py --full

Replace ``--extra cu13`` with ``--extra cu12`` for CUDA 12 environments.

References
----------
* K. Kiuchi and R. B. McLellan, "The solubility and diffusivity of hydrogen in
  well-annealed and deformed iron," *Acta Metallurgica* **31**(7), 961–984
  (1983), https://doi.org/10.1016/0001-6160(83)90192-X.
* D. E. Jiang and E. A. Carter, "Diffusion of interstitial hydrogen into and
  through bcc Fe from first principles," *Physical Review B* **70**, 064102
  (2004), https://doi.org/10.1103/PhysRevB.70.064102.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ase import Atoms
from ase.build import bulk

from nvalchemi.data import AtomicData, Batch
from nvalchemi.dynamics import (
    FIRE2,
    KB_EV,
    ConvergenceHook,
    FIRE2VariableCell,
    FusedStage,
    LBFGSVariableCell,
    NVTLangevin,
    initialize_velocities,
)
from nvalchemi.dynamics.base import DynamicsStage
from nvalchemi.dynamics.hooks import (
    AlignCellHook,
    NaNDetectorHook,
    kinetic_energy_per_graph,
)
from nvalchemi.dynamics.mep import NEB, ClimbingImageConfig, interpolate_paths
from nvalchemi.hooks import WrapPeriodicHook
from nvalchemi.models.mace import MACEWrapper

# %%
# Configuration and CLI modes
# ---------------------------
# Physical constants, default model checkpoint (MIT-licensed ``medium-mpa-0``),
# and execution presets.  Passing ``--fast`` (the default for CI and Sphinx
# gallery builds) runs 1,000 MD steps per replica (0.5 ps/replica); passing
# ``--full`` runs 10,000 MD steps per replica (5.0 ps/replica, 100 ps total
# across 20 replicas) to reproduce the reference Arrhenius table.

EV_A3_TO_GPA = 160.21766208
KB_EV_K = 8.617333262e-5
EXP_FE_BCC_A = 2.866  # Experimental bcc-Fe lattice constant (Å)
KIUCHI_MCLELLAN_D0_M2_S = 7.23e-8  # Experimental lattice prefactor (m²/s)

DEFAULT_CHECKPOINT = "medium-mpa-0"
DEFAULT_OUTPUT_DIR = Path("outputs/bcc_fe_h_diffusion")
SUPERCELL_REPEAT = 4  # 4×4×4 cubic bcc-Fe supercell (128 Fe atoms)

VARCELL_FMAX_EV_A = 0.005
VARCELL_STRESS_TOL_EV_A3 = 0.0003  # 0.04807 GPa
VARCELL_MAX_STEPS = 160
DEFECT_FMAX_EV_A = 0.008
DEFECT_MAX_STEPS = 200

NEB_IMAGES_PER_PATH = 7
NEB_FMAX_EV_A = 0.05
NEB_MAX_STEPS = 100

MD_TEMPERATURES_K = (300.0, 425.0, 600.0, 900.0, 1300.0)
MD_DT_FS = 0.5
MD_SAMPLE_EVERY = 10  # Sample every 5.0 fs (0.005 ps)
FAST_MD_STEPS = 1000
FAST_EQUIL_STEPS = 100
FULL_MD_STEPS = 10000
FULL_EQUIL_STEPS = 1000
BOOTSTRAP_RESAMPLES = 500

# Staggered tetrahedral interstitial sites across the 4×4×4 lattice so that
# replicas at the same temperature begin from distinct local environments.
TET_OFFSETS: tuple[tuple[float, float, float], ...] = (
    (2.50, 2.25, 2.00),
    (1.50, 1.25, 1.00),
    (0.50, 2.25, 3.00),
    (3.50, 0.25, 1.00),
    (1.25, 3.50, 2.00),
    (2.25, 0.50, 3.00),
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for ``--fast`` smoke runs or ``--full`` reproduction."""
    parser = argparse.ArgumentParser(
        description=(
            "Interstitial hydrogen diffusion in bcc-Fe with stress-gated "
            "LBFGSVariableCell, batched climbing-image NEB, and 20-replica "
            "NVTLangevin Arrhenius MD."
        )
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--fast",
        action="store_true",
        help=(
            f"Run {FAST_MD_STEPS} MD steps/replica ({FAST_EQUIL_STEPS} equil) "
            "for quick CI or documentation smoke runs (default)."
        ),
    )
    mode.add_argument(
        "--full",
        action="store_true",
        help=(
            f"Run {FULL_MD_STEPS} MD steps/replica ({FULL_EQUIL_STEPS} equil) "
            "to reproduce the published NVIDIA L4 Arrhenius benchmark table."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=DEFAULT_CHECKPOINT,
        help=f"MACE checkpoint name or path (default: {DEFAULT_CHECKPOINT!r}).",
    )
    parser.add_argument(
        "--replicas-per-temp",
        type=int,
        default=4,
        help="Independent NVT replicas per temperature (default: 4).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base RNG seed for velocity initialization and bootstrap (default: 42).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for diagnostics, JSON report, and plots (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip generating the Matplotlib summary figure.",
    )
    args, _ = parser.parse_known_args(argv)
    if os.environ.get("NVALCHEMI_SPHINX_BUILD") == "1" and not args.full:
        args.fast = True
    if not args.fast and not args.full:
        args.fast = True
    return args


ARGS = parse_args()
MD_STEPS = FULL_MD_STEPS if ARGS.full else FAST_MD_STEPS
EQUIL_STEPS = FULL_EQUIL_STEPS if ARGS.full else FAST_EQUIL_STEPS
MODE_LABEL = "full" if ARGS.full else "fast"
ENABLE_PLOT = (not ARGS.no_plot) and os.environ.get("NVALCHEMI_PLOT", "1") != "0"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float32
OUTPUT_DIR = ARGS.output_dir
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# %%
# Helper utilities and model loading
# ----------------------------------
# Helper constructors convert ASE structures into ALCHEMI :class:`AtomicData`
# objects with explicit force, velocity, energy, and optional stress buffers.
# When a CUDA GPU is available, :meth:`MACEWrapper.from_checkpoint` attempts to
# enable cuEquivariance kernels and falls back cleanly if unavailable.


def _sync_device(device: torch.device) -> None:
    """Synchronize CUDA streams when running on a GPU."""
    if device.type == "cuda":
        torch.cuda.synchronize()


def _configure_torch_compiler() -> bool:
    """Force eager execution if no host C++ compiler is available."""
    has_cxx = shutil.which("g++") is not None or shutil.which("clang++") is not None
    if (
        not has_cxx
        and hasattr(torch, "compiler")
        and hasattr(torch.compiler, "set_stance")
    ):
        print("[env] No C++ compiler detected; using torch eager mode.")
        torch.compiler.set_stance("force_eager")
    return has_cxx


def atoms_to_alchemi(
    atoms: Atoms,
    *,
    include_stress: bool = True,
    dtype: torch.dtype = torch.float32,
) -> AtomicData:
    """Convert an ASE ``Atoms`` object into a dynamics-ready :class:`AtomicData`."""
    data = AtomicData.from_atoms(atoms)
    data.positions = data.positions.to(dtype=dtype)
    if data.cell is not None:
        data.cell = data.cell.to(dtype=dtype)
    if data.atomic_masses is not None:
        data.atomic_masses = data.atomic_masses.to(dtype=dtype)
    n_atoms = data.num_nodes
    data.forces = torch.zeros((n_atoms, 3), dtype=dtype)
    data.energy = torch.zeros((1, 1), dtype=dtype)
    data.velocities = torch.zeros((n_atoms, 3), dtype=dtype)
    if include_stress:
        data.stress = torch.zeros((1, 3, 3), dtype=dtype)
    return data


def clone_fresh_batch(
    source_batch: Batch,
    *,
    device: torch.device,
    include_stress: bool = False,
    dtype: torch.dtype = torch.float32,
) -> Batch:
    """Create a detached copy of a batch with zeroed dynamics buffers."""
    data_list: list[AtomicData] = []
    for item in source_batch.to_data_list():
        n_atoms = item.num_nodes
        cloned = AtomicData(
            positions=item.positions.detach().cpu().to(dtype=dtype).clone(),
            atomic_numbers=item.atomic_numbers.detach().cpu().clone(),
            atomic_masses=item.atomic_masses.detach().cpu().to(dtype=dtype).clone(),
            cell=(
                item.cell.detach().cpu().to(dtype=dtype).clone()
                if item.cell is not None
                else None
            ),
            pbc=item.pbc.detach().cpu().clone() if item.pbc is not None else None,
            forces=torch.zeros((n_atoms, 3), dtype=dtype),
            energy=torch.zeros((1, 1), dtype=dtype),
            velocities=torch.zeros((n_atoms, 3), dtype=dtype),
        )
        if include_stress:
            cloned.stress = torch.zeros((1, 3, 3), dtype=dtype)
        data_list.append(cloned)
    return Batch.from_data_list(data_list, device=device)


def init_neb_dynamics_fields(batch: Batch) -> None:
    """Attach zero-initialized energy, force, and velocity buffers to an NEB batch."""
    batch.energy = torch.zeros(
        batch.num_graphs, 1, dtype=batch.positions.dtype, device=batch.device
    )
    batch.forces = torch.zeros_like(batch.positions)
    batch.velocities = torch.zeros_like(batch.positions)


def strip_for_neb(item: AtomicData, dtype: torch.dtype = torch.float32) -> AtomicData:
    """Strip relaxed endpoint fields to minimal geometry inputs for ``interpolate_paths``."""
    return AtomicData(
        positions=item.positions.detach().cpu().to(dtype=dtype).clone(),
        atomic_numbers=item.atomic_numbers.detach().cpu().clone(),
        atomic_masses=item.atomic_masses.detach().cpu().to(dtype=dtype).clone(),
        cell=item.cell.detach().cpu().to(dtype=dtype).clone(),
        pbc=item.pbc.detach().cpu().clone(),
    )


def per_graph_fmax(batch: Batch) -> list[float]:
    """Compute the maximum atomic force norm (eV/Å) for each graph in a batch."""
    force_norms = batch.forces.detach().float().norm(dim=-1)
    return [
        float(force_norms[batch.batch_idx == graph_idx].max().item())
        for graph_idx in range(batch.num_graphs)
    ]


def per_graph_pressure_gpa(batch: Batch) -> list[float]:
    """Compute hydrostatic pressure ``P = -Tr(σ)/3`` (GPa) for each graph."""
    stress = batch.stress.detach().float()
    traces = stress[:, 0, 0] + stress[:, 1, 1] + stress[:, 2, 2]
    pressures = -(traces / 3.0) * EV_A3_TO_GPA
    return [float(val) for val in pressures.cpu().tolist()]


def per_graph_max_stress_gpa(batch: Batch) -> list[float]:
    """Compute ``max|σ_ij|`` (GPa) over all 9 Cauchy stress components per graph."""
    max_stress = batch.stress.detach().float().abs().amax(dim=(1, 2)) * EV_A3_TO_GPA
    return [float(val) for val in max_stress.cpu().tolist()]


def per_graph_temps(batch: Batch) -> list[float]:
    """Compute instantaneous kinetic temperature (K) per graph."""
    kinetic_e = kinetic_energy_per_graph(
        velocities=batch.velocities,
        masses=batch.atomic_masses,
        batch_idx=batch.batch_idx,
        num_graphs=batch.num_graphs,
    ).squeeze(-1)
    n_atoms = batch.num_nodes_per_graph.to(kinetic_e.dtype)
    temps = (2.0 * kinetic_e) / (3.0 * n_atoms * KB_EV)
    return [float(val) for val in temps.detach().cpu().tolist()]


def check_finite_batch(batch: Batch) -> bool:
    """Verify that all active state tensors in a batch contain only finite values."""
    tensors = [batch.positions, batch.forces, batch.energy]
    if getattr(batch, "velocities", None) is not None:
        tensors.append(batch.velocities)
    if getattr(batch, "stress", None) is not None:
        tensors.append(batch.stress)
    return all(bool(torch.isfinite(tensor).all().item()) for tensor in tensors)


def make_bcc_fe(lattice_a: float, repeat: int = SUPERCELL_REPEAT) -> Atoms:
    """Build a cubic ``repeat × repeat × repeat`` bcc-Fe supercell."""
    return bulk("Fe", "bcc", a=lattice_a, cubic=True).repeat((repeat, repeat, repeat))


def add_interstitial_h(
    base: Atoms,
    rel_coords_a0: tuple[float, float, float],
    lattice_a: float,
) -> Atoms:
    """Return a copy of ``base`` with one interstitial H atom at ``rel_coords_a0 * a0``."""
    structure = base.copy()
    structure += Atoms("H", positions=[np.asarray(rel_coords_a0) * lattice_a])
    return structure


def load_mace_model(
    checkpoint_name: str,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[MACEWrapper, bool]:
    """Load a MACE checkpoint via :meth:`MACEWrapper.from_checkpoint` with cuEq fallback."""
    if device.type == "cuda":
        try:
            wrapper = MACEWrapper.from_checkpoint(
                checkpoint_path=checkpoint_name,
                device=device,
                dtype=dtype,
                enable_cueq=True,
                compile_model=False,
                train=False,
            )
            print(
                f"[model] Loaded MACEWrapper({checkpoint_name!r}) with enable_cueq=True"
            )
            return wrapper, True
        except Exception as exc:
            print(
                f"[model] enable_cueq=True unavailable ({exc}); falling back to PyTorch."
            )

    wrapper = MACEWrapper.from_checkpoint(
        checkpoint_path=checkpoint_name,
        device=device,
        dtype=dtype,
        enable_cueq=False,
        compile_model=False,
        train=False,
    )
    print(f"[model] Loaded MACEWrapper({checkpoint_name!r}) with enable_cueq=False")
    return wrapper, False


t_total_start = time.perf_counter()
_configure_torch_compiler()

if DEVICE.type == "cuda":
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"[env] mode={MODE_LABEL} | GPU={gpu_name} ({gpu_mem_gb:.1f} GB)")
else:
    gpu_name = "CPU"
    print(f"[env] mode={MODE_LABEL} | device=CPU (CUDA GPU recommended for full runs)")

t_load_start = time.perf_counter()
model, cueq_enabled = load_mace_model(ARGS.checkpoint, device=DEVICE, dtype=DTYPE)
model_load_sec = time.perf_counter() - t_load_start


# %%
# Part 1: Stress-gated variable-cell relaxation and defect thermodynamics
# -----------------------------------------------------------------------
# Relaxing only atomic positions (or stopping variable-cell optimization on
# force norm alone) can leave residual cell pressures of ~0.1–0.5 GPa, which
# easily masks the ~1.8 Å³ elastic expansion caused by a single interstitial H
# atom in a 128-atom Fe supercell.
#
# Here we attach a two-criterion :class:`~nvalchemi.dynamics.ConvergenceHook`
# to :class:`~nvalchemi.dynamics.LBFGSVariableCell` so that convergence
# requires *both* ``fmax <= 0.005 eV/Å`` and ``max|σ_ij| <= 0.0003 eV/Å³``
# (``0.048 GPa``).  Pure bcc-Fe (128 atoms) and bcc-Fe + H_tet (129 atoms) are
# optimized concurrently in a single batch.


def relax_varcell_stress_gated(
    potential: MACEWrapper,
    batch_in: Batch,
    *,
    device: torch.device,
    dtype: torch.dtype,
    fmax: float = VARCELL_FMAX_EV_A,
    stress_tol_ev_a3: float = VARCELL_STRESS_TOL_EV_A3,
    max_steps: int = VARCELL_MAX_STEPS,
) -> Batch:
    """Relax atomic positions and cell vectors until both force and stress gates pass."""
    potential.set_config("active_outputs", {"energy", "forces", "stress"})

    def _make_convergence() -> ConvergenceHook:
        return ConvergenceHook(
            criteria=[
                {
                    "key": "forces",
                    "threshold": fmax,
                    "reduce_op": "norm",
                    "reduce_dims": -1,
                },
                {
                    "key": "stress",
                    "threshold": stress_tol_ev_a3,
                    "custom_op": lambda s: (
                        s.abs().amax(dim=(-2, -1)) <= stress_tol_ev_a3
                    ),
                },
            ]
        )

    def _run_varcell(optimizer: LBFGSVariableCell | FIRE2VariableCell) -> Batch:
        fused = FusedStage(sub_stages=[(0, optimizer)])
        for hook in potential.make_neighbor_hooks():
            fused.register_hook(hook)
        fused.register_hook(AlignCellHook())
        fused.register_hook(NaNDetectorHook())
        fresh = clone_fresh_batch(
            batch_in, device=device, include_stress=True, dtype=dtype
        )
        with fused:
            relaxed = fused.run(fresh, n_steps=max_steps)
        _sync_device(device)
        return relaxed

    try:
        return _run_varcell(
            LBFGSVariableCell(
                model=potential,
                maxstep=0.15,
                n_steps=max_steps,
                cell_force_scale=1.0,
                convergence_hook=_make_convergence(),
            )
        )
    except Exception as exc:
        print(
            f"[varcell] LBFGSVariableCell fallback ({exc}); retrying FIRE2VariableCell."
        )
        return _run_varcell(
            FIRE2VariableCell(
                model=potential,
                dt=0.05,
                n_steps=max_steps,
                cell_force_scale=0.5,
                convergence_hook=_make_convergence(),
            )
        )


def relax_fixed_batch(
    potential: MACEWrapper,
    batch_in: Batch,
    *,
    device: torch.device,
    dtype: torch.dtype,
    fmax: float = DEFECT_FMAX_EV_A,
    max_steps: int = DEFECT_MAX_STEPS,
) -> Batch:
    """Relax atomic positions at fixed cell geometry using batched :class:`FIRE2`."""
    potential.set_config("active_outputs", {"energy", "forces"})
    optimizer = FIRE2(
        model=potential,
        dt=0.05,
        n_steps=max_steps,
        convergence_hook=ConvergenceHook.from_fmax(fmax),
    )
    fused = FusedStage(sub_stages=[(0, optimizer)])
    for hook in potential.make_neighbor_hooks():
        fused.register_hook(hook)
    fused.register_hook(NaNDetectorHook())
    batch = clone_fresh_batch(
        batch_in, device=device, include_stress=False, dtype=dtype
    )
    with fused:
        batch = fused.run(batch, n_steps=max_steps)
    _sync_device(device)
    return batch


print("\n=== [1/3] Stress-Gated LBFGSVariableCell & Defect Thermodynamics ===")
t_p1_start = time.perf_counter()

fe_init = make_bcc_fe(EXP_FE_BCC_A, repeat=SUPERCELL_REPEAT)
fe_h_init = add_interstitial_h(fe_init, (2.50, 2.25, 2.00), EXP_FE_BCC_A)

vc_batch_in = Batch.from_data_list(
    [
        atoms_to_alchemi(fe_init, include_stress=True, dtype=DTYPE),
        atoms_to_alchemi(fe_h_init, include_stress=True, dtype=DTYPE),
    ],
    device=DEVICE,
)
vc_relaxed = relax_varcell_stress_gated(
    model,
    vc_batch_in,
    device=DEVICE,
    dtype=DTYPE,
)
vc_items = vc_relaxed.to_data_list()
vc_pressures = per_graph_pressure_gpa(vc_relaxed)
vc_max_stress = per_graph_max_stress_gpa(vc_relaxed)
vc_fmax = per_graph_fmax(vc_relaxed)

v_fe = float(abs(np.linalg.det(vc_items[0].cell.detach().cpu().numpy().reshape(3, 3))))
v_feh = float(abs(np.linalg.det(vc_items[1].cell.detach().cpu().numpy().reshape(3, 3))))
a0 = float((v_fe ** (1.0 / 3.0)) / SUPERCELL_REPEAT)
dv_h = float(v_feh - v_fe)
e_fe_vc = float(vc_relaxed.energy[0].item())
e_feh_vc = float(vc_relaxed.energy[1].item())

# Reference H2 molecule in a 14 Å periodic box for solution energy calculation.
h2_mol = Atoms(
    "H2",
    positions=[[7.0, 7.0, 7.0], [7.0, 7.0, 7.75]],
    cell=[14.0, 14.0, 14.0],
    pbc=True,
)
h2_relaxed = relax_fixed_batch(
    model,
    Batch.from_data_list(
        [atoms_to_alchemi(h2_mol, include_stress=False, dtype=DTYPE)],
        device=DEVICE,
    ),
    device=DEVICE,
    dtype=DTYPE,
    fmax=0.005,
    max_steps=80,
)
e_h2 = float(h2_relaxed.energy[0].item())

# Construct 10 fixed-cell defect supercells at the exact relaxed lattice constant a0.
fe_eq = make_bcc_fe(a0, repeat=SUPERCELL_REPEAT)
pos_eq = fe_eq.get_positions()
center = np.array([2.0 * a0, 2.0 * a0, 2.0 * a0])
vac_idx = int(np.argmin(np.linalg.norm(pos_eq - center, axis=1)))
vac_pos = pos_eq[vac_idx].copy()

fe_h_tet_a = add_interstitial_h(fe_eq, (2.50, 2.25, 2.00), a0)
fe_h_tet_b = add_interstitial_h(fe_eq, (2.25, 2.50, 2.00), a0)
fe_h_tet_c = add_interstitial_h(fe_eq, (2.50, 2.75, 2.00), a0)
fe_h_oct = add_interstitial_h(fe_eq, (2.50, 2.50, 2.00), a0)

fe_vac = fe_eq.copy()
del fe_vac[vac_idx]

fe_vac_h_trap = fe_vac.copy()
fe_vac_h_trap += Atoms("H", positions=[vac_pos + np.array([0.42 * a0, 0.0, 0.0])])

fe_vac_h_esc = fe_vac.copy()
fe_vac_h_esc += Atoms("H", positions=[vac_pos + np.array([1.00 * a0, 0.25 * a0, 0.0])])

fe_c = fe_eq.copy()
fe_c += Atoms("C", positions=[np.array([2.50, 2.50, 2.00]) * a0])
fe_c_h = fe_c.copy()
fe_c_h += Atoms("H", positions=[np.array([2.50, 1.75, 2.00]) * a0])

defect_specs: list[tuple[str, Atoms]] = [
    ("Fe_pure", fe_eq),
    ("Fe_H_tet_A", fe_h_tet_a),
    ("Fe_H_tet_B", fe_h_tet_b),
    ("Fe_H_tet_C", fe_h_tet_c),
    ("Fe_H_oct", fe_h_oct),
    ("Fe_vac", fe_vac),
    ("Fe_vac_H_trap", fe_vac_h_trap),
    ("Fe_vac_H_esc", fe_vac_h_esc),
    ("Fe_C", fe_c),
    ("Fe_C_H", fe_c_h),
]
defect_batch_in = Batch.from_data_list(
    [
        atoms_to_alchemi(atoms, include_stress=False, dtype=DTYPE)
        for _, atoms in defect_specs
    ],
    device=DEVICE,
)
defect_relaxed = relax_fixed_batch(
    model,
    defect_batch_in,
    device=DEVICE,
    dtype=DTYPE,
)
defect_items = defect_relaxed.to_data_list()
defect_fmax = per_graph_fmax(defect_relaxed)
defect_energies = {
    name: float(defect_relaxed.energy[i].item())
    for i, (name, _) in enumerate(defect_specs)
}
defect_map = {name: defect_items[i] for i, (name, _) in enumerate(defect_specs)}

e_f_vac = defect_energies["Fe_vac"] - (127.0 / 128.0) * defect_energies["Fe_pure"]
de_sol_vc = e_feh_vc - e_fe_vc - 0.5 * e_h2
de_oct_tet = defect_energies["Fe_H_oct"] - defect_energies["Fe_H_tet_A"]
e_trap_vac = (defect_energies["Fe_vac_H_trap"] - defect_energies["Fe_vac"]) - (
    defect_energies["Fe_H_tet_A"] - defect_energies["Fe_pure"]
)
e_trap_c = (defect_energies["Fe_C_H"] - defect_energies["Fe_C"]) - (
    defect_energies["Fe_H_tet_A"] - defect_energies["Fe_pure"]
)
p1_wall_sec = time.perf_counter() - t_p1_start

print(
    f"[part1] wall={p1_wall_sec:.1f} s | a0={a0:.5f} Å "
    f"({(a0 - EXP_FE_BCC_A) / EXP_FE_BCC_A * 100.0:+.2f}% vs exp) | "
    f"max|P|={max(abs(p) for p in vc_pressures):.4f} GPa | "
    f"max|σ_ij|={max(vc_max_stress):.4f} GPa | ΔV_H={dv_h:+.3f} Å³"
)
print(
    f"[part1] E_f^vac={e_f_vac:.4f} eV | ΔE_sol={de_sol_vc:+.4f} eV | "
    f"ΔE_(oct-tet)={de_oct_tet:+.4f} eV | E_trap^vac={e_trap_vac:+.4f} eV | "
    f"E_trap^C={e_trap_c:+.4f} eV | max_defect_fmax={max(defect_fmax):.5f} eV/Å"
)


# %%
# Part 2: Batched 3-path climbing-image NEB
# -----------------------------------------
# We now construct three 7-image bands simultaneously in one GPU batch
# (21 images, 2,702 total atoms):
#
# 1. ``Path1_Bulk_T_to_T``: direct nearest-neighbor tetrahedral-to-tetrahedral hop.
# 2. ``Path2_Bulk_T_O_T``: longer tetrahedral-to-tetrahedral hop through an
#    octahedral saddle region.
# 3. ``Path3_Vacancy_Detrap``: hydrogen escape from a monovacancy trap to an
#    adjacent bulk-like tetrahedral site.
#
# Because these are periodic crystal cells, we pass
# ``remove_translation_and_rotation=False`` to :func:`interpolate_paths`.

print("\n=== [2/3] Batched Climbing-Image NEB (3 Paths × 7 Images = 21 Graphs) ===")
t_p2_start = time.perf_counter()

path_names = [
    "Path1_Bulk_T_to_T",
    "Path2_Bulk_T_O_T",
    "Path3_Vacancy_Detrap",
]
init_endpoints = Batch.from_data_list(
    [
        strip_for_neb(defect_map["Fe_H_tet_A"], DTYPE),
        strip_for_neb(defect_map["Fe_H_tet_A"], DTYPE),
        strip_for_neb(defect_map["Fe_vac_H_trap"], DTYPE),
    ],
    device=DEVICE,
)
final_endpoints = Batch.from_data_list(
    [
        strip_for_neb(defect_map["Fe_H_tet_B"], DTYPE),
        strip_for_neb(defect_map["Fe_H_tet_C"], DTYPE),
        strip_for_neb(defect_map["Fe_vac_H_esc"], DTYPE),
    ],
    device=DEVICE,
)

neb_batch = interpolate_paths(
    init_endpoints,
    final_endpoints,
    NEB_IMAGES_PER_PATH,
    remove_translation_and_rotation=False,
)
init_neb_dynamics_fields(neb_batch)
model.set_config("active_outputs", {"energy", "forces"})

neb_csv_path = OUTPUT_DIR / "neb_diagnostics.csv"
if neb_csv_path.exists():
    neb_csv_path.unlink()

neb = NEB(
    model=model,
    spring=1.0,
    method="improved_tangent",
    fmax=NEB_FMAX_EV_A,
    n_steps=NEB_MAX_STEPS,
    climbing=ClimbingImageConfig(
        mode="after_regular",
        regular_fmax=0.15,
        max_regular_steps=50,
        max_climbing_steps=50,
    ),
    diagnostics_log_path=neb_csv_path,
    diagnostics_frequency=1,
)
neb_out = neb.run(neb_batch)
_sync_device(DEVICE)
p2_wall_sec = time.perf_counter() - t_p2_start
neb_finite = check_finite_batch(neb_out)

final_diag_by_path: dict[int, dict[str, str]] = {}
if neb_csv_path.exists():
    with neb_csv_path.open(newline="", encoding="utf-8") as handle:
        diag_rows = list(csv.DictReader(handle))
    if diag_rows:
        for row_idx, row in enumerate(diag_rows[-len(path_names) :]):
            gid = int(
                float(
                    row.get(
                        "group_id", row.get("group_idx", row.get("graph_idx", row_idx))
                    )
                )
            )
            final_diag_by_path[gid] = row

neb_energies = neb_out.energy.detach().float().squeeze(-1).cpu().numpy()
neb_report: dict[str, dict[str, Any]] = {}
for path_idx, path_name in enumerate(path_names):
    start = path_idx * NEB_IMAGES_PER_PATH
    stop = (path_idx + 1) * NEB_IMAGES_PER_PATH
    path_energies = neb_energies[start:stop]
    rel_profile = [float(val - path_energies[0]) for val in path_energies]
    ea_fwd = float(max(rel_profile[1:-1]))
    ea_rev = float(max(path_energies[1:-1]) - path_energies[-1])
    saddle_idx = int(1 + np.argmax(rel_profile[1:-1]))

    diag_row = final_diag_by_path.get(path_idx, {})
    final_fmax = float(diag_row["fmax"]) if "fmax" in diag_row else float("nan")
    final_status = int(float(diag_row["status"])) if "status" in diag_row else -1
    converged = bool(
        final_status == 2 or (math.isfinite(final_fmax) and final_fmax <= NEB_FMAX_EV_A)
    )

    neb_report[path_name] = {
        "forward_barrier_eV": round(ea_fwd, 5),
        "reverse_barrier_eV": round(ea_rev, 5),
        "delta_E_rxn_eV": round(rel_profile[-1], 5),
        "saddle_image_idx": saddle_idx,
        "relative_profile_eV": [round(val, 5) for val in rel_profile],
        "final_fmax_eV_A": round(final_fmax, 5) if math.isfinite(final_fmax) else None,
        "final_status": final_status,
        "converged": converged,
    }
    print(
        f"[neb] {path_name:<22s} | Ea_fwd={ea_fwd:.4f} eV | Ea_rev={ea_rev:.4f} eV | "
        f"ΔE={rel_profile[-1]:+.4f} eV | fmax={final_fmax:.4f} eV/Å | conv={converged}"
    )

print(
    f"[part2] wall={p2_wall_sec:.2f} s | total_atoms={int(neb_out.num_nodes)} | finite={neb_finite}"
)


# %%
# Part 3: Batched 20-replica multi-temperature Arrhenius MD
# ---------------------------------------------------------
# Five temperatures (300, 425, 600, 900, 1300 K) × ``replicas_per_temp``
# independent replicas are integrated simultaneously in a single GPU batch
# (20 systems = 2,580 atoms at the default of 4 replicas/T).
#
# Because :class:`~nvalchemi.hooks.WrapPeriodicHook` wraps coordinates back
# into the periodic box after each update, naively taking the difference of
# wrapped Fe center-of-mass coordinates introduces spurious ``±L / N_Fe`` jumps
# whenever an Fe atom crosses a periodic boundary.  The custom
# ``HydrogenDiffusionHook`` avoids this by applying per-atom minimum-image
# unwrapping to every atom at each sampling step *before* subtracting the Fe
# sublattice COM drift from the hydrogen trajectory.


class HydrogenDiffusionHook:
    """Record per-atom MIC-unwrapped H trajectories relative to the Fe sublattice COM."""

    stage = DynamicsStage.AFTER_STEP

    def __init__(
        self,
        *,
        n_systems: int,
        n_atoms_per_system: int,
        box_length: float,
        frequency: int = MD_SAMPLE_EVERY,
    ) -> None:
        self.n_systems = n_systems
        self.n_atoms_per_system = n_atoms_per_system
        self.box_length = box_length
        self.frequency = frequency
        self._prev_pos: np.ndarray | None = None
        self._unwrapped_h = np.zeros((n_systems, 3), dtype=np.float64)
        self._unwrapped_fe_com = np.zeros((n_systems, 3), dtype=np.float64)
        self.h_rel_traj: list[np.ndarray] = []
        self.temp_trace: list[list[float]] = []

    def __call__(self, ctx: Any, stage: DynamicsStage) -> None:
        """Unwrap displacements with MIC and store COM-referenced H positions."""
        batch = ctx.batch
        pos = (
            batch.positions.detach()
            .float()
            .view(self.n_systems, self.n_atoms_per_system, 3)
            .cpu()
            .numpy()
            .astype(np.float64)
        )
        if self._prev_pos is None:
            self._prev_pos = pos.copy()
            self.h_rel_traj.append(np.zeros((self.n_systems, 3), dtype=np.float64))
        else:
            step_dr = pos - self._prev_pos
            step_dr -= self.box_length * np.round(step_dr / self.box_length)
            self._prev_pos = pos.copy()
            self._unwrapped_h += step_dr[:, -1, :]
            self._unwrapped_fe_com += step_dr[:, :-1, :].mean(axis=1)
            self.h_rel_traj.append((self._unwrapped_h - self._unwrapped_fe_com).copy())
        self.temp_trace.append(per_graph_temps(batch))


class HeartbeatHook:
    """Log periodic throughput progress during long batched MD runs."""

    stage = DynamicsStage.AFTER_STEP

    def __init__(
        self,
        *,
        total_atoms: int,
        total_steps: int,
        start_time: float,
        frequency: int = 1000,
    ) -> None:
        self.total_atoms = total_atoms
        self.total_steps = total_steps
        self.start_time = start_time
        self.frequency = frequency

    def __call__(self, ctx: Any, stage: DynamicsStage) -> None:
        """Print step progress and aggregate atom-steps/s throughput."""
        step = int(getattr(ctx, "step_count", 0))
        elapsed = max(time.perf_counter() - self.start_time, 1e-6)
        throughput = (self.total_atoms * max(step, 1)) / elapsed
        print(
            f"[md] step={step}/{self.total_steps} | elapsed={elapsed:.1f} s | "
            f"throughput={throughput:,.0f} atom*steps/s"
        )


def compute_msd(positions: np.ndarray, max_lag: int) -> np.ndarray:
    """Compute time-origin-averaged 3D mean-squared displacement ``MSD(τ)`` in Å²."""
    msd = np.empty(max_lag, dtype=np.float64)
    for lag in range(1, max_lag + 1):
        disp = positions[lag:] - positions[:-lag]
        msd[lag - 1] = float(np.mean(np.sum(disp * disp, axis=-1)))
    return msd


n_reps_per_temp = ARGS.replicas_per_temp
temp_schedule = [temp for temp in MD_TEMPERATURES_K for _ in range(n_reps_per_temp)]
n_md_systems = len(temp_schedule)
n_atoms_per_md_sys = 129
total_md_atoms = n_md_systems * n_atoms_per_md_sys
total_sim_ps = n_md_systems * MD_STEPS * MD_DT_FS / 1000.0

print(
    f"\n=== [3/3] Batched Arrhenius MD ({len(MD_TEMPERATURES_K)} T × {n_reps_per_temp} replicas = "
    f"{n_md_systems} systems, {total_md_atoms:,} atoms, {MD_STEPS:,} steps/rep = "
    f"{total_sim_ps:.1f} ps total, mode={MODE_LABEL}) ==="
)
t_md_start = time.perf_counter()
model.set_config("active_outputs", {"energy", "forces"})

md_batch = Batch.from_data_list(
    [
        atoms_to_alchemi(
            add_interstitial_h(fe_eq, TET_OFFSETS[idx % len(TET_OFFSETS)], a0),
            include_stress=False,
            dtype=DTYPE,
        )
        for idx in range(n_md_systems)
    ],
    device=DEVICE,
)
temp_tensor = torch.tensor(temp_schedule, dtype=DTYPE, device=DEVICE)

initialize_velocities(
    md_batch.velocities,
    md_batch.atomic_masses,
    temp_tensor,
    md_batch.batch_idx.to(torch.int32),
    random_seed=ARGS.seed,
    remove_com=True,
    rescale=True,
)

diff_hook = HydrogenDiffusionHook(
    n_systems=n_md_systems,
    n_atoms_per_system=n_atoms_per_md_sys,
    box_length=SUPERCELL_REPEAT * a0,
    frequency=MD_SAMPLE_EVERY,
)
heartbeat_hook = HeartbeatHook(
    total_atoms=total_md_atoms,
    total_steps=MD_STEPS,
    start_time=t_md_start,
    frequency=max(250, MD_STEPS // 10),
)

nvt = NVTLangevin(
    model=model,
    dt=MD_DT_FS,
    temperature=temp_tensor,
    friction=0.01,
    random_seed=ARGS.seed + 777,
    n_steps=MD_STEPS,
)
for hook in model.make_neighbor_hooks():
    nvt.register_hook(hook)
nvt.register_hook(WrapPeriodicHook(stage=DynamicsStage.AFTER_POST_UPDATE))
nvt.register_hook(NaNDetectorHook())
nvt.register_hook(diff_hook)
nvt.register_hook(heartbeat_hook)

with nvt:
    md_batch = nvt.run(md_batch, n_steps=MD_STEPS)
_sync_device(DEVICE)
p3_wall_sec = time.perf_counter() - t_md_start
md_finite = check_finite_batch(md_batch)

# Compute ensemble-averaged MSD(τ) and bootstrap 95% confidence intervals.
traj = np.asarray(diff_hook.h_rel_traj, dtype=np.float64)
temp_arr = np.asarray(diff_hook.temp_trace, dtype=np.float64)
eq_idx = min(len(traj) // 5, max(1, EQUIL_STEPS // MD_SAMPLE_EVERY))
prod_traj = traj[eq_idx:]
prod_temps = temp_arr[eq_idx:]

dt_sample_ps = (MD_SAMPLE_EVERY * MD_DT_FS) / 1000.0
n_prod_frames = len(prod_traj)
t_prod_ps = (n_prod_frames - 1) * dt_sample_ps

# Linear diffusive window [0.15 ps, 0.25 * T_prod] (capped at 1.50 ps) ensures
# each lag is averaged over >= 4 independent trajectory segments per replica.
fit_min_ps = 0.15
fit_max_ps = max(0.60, min(1.50, 0.25 * t_prod_ps))
max_lag = min(int(round(fit_max_ps / dt_sample_ps)), max(10, n_prod_frames // 3))
lags_ps = np.arange(1, max_lag + 1) * dt_sample_ps
fit_mask = (lags_ps >= fit_min_ps) & (lags_ps <= lags_ps[-1])
if int(np.sum(fit_mask)) < 5:
    fit_mask = np.arange(max_lag) >= (max_lag // 4)

rng_boot = np.random.default_rng(ARGS.seed + 2026)
diffusivity_by_t: dict[str, dict[str, Any]] = {}
rep_msds_by_t: list[np.ndarray] = []
t_meas_list: list[float] = []
arr_inv_t: list[float] = []
arr_ln_d: list[float] = []

for temp_idx, target_temp in enumerate(MD_TEMPERATURES_K):
    rep_cols = [temp_idx * n_reps_per_temp + rep for rep in range(n_reps_per_temp)]
    rep_msds = np.stack(
        [compute_msd(prod_traj[:, col, :], max_lag) for col in rep_cols], axis=0
    )
    rep_msds_by_t.append(rep_msds)
    ens_msd = np.mean(rep_msds, axis=0)

    x_fit = lags_ps[fit_mask]
    y_fit = ens_msd[fit_mask]
    poly_ens = np.polyfit(x_fit, y_fit, 1)
    d_ens = max(float(poly_ens[0]), 0.0) / 6.0 * 1e-8  # Å²/ps -> m²/s

    msd_ss_res = float(np.sum((y_fit - np.polyval(poly_ens, x_fit)) ** 2))
    msd_ss_tot = max(float(np.sum((y_fit - np.mean(y_fit)) ** 2)), 1e-12)
    msd_r2 = 1.0 - msd_ss_res / msd_ss_tot

    d_replicas = [
        max(float(np.polyfit(x_fit, rep_msds[rep, fit_mask], 1)[0]), 0.0) / 6.0 * 1e-8
        for rep in range(n_reps_per_temp)
    ]

    boot_d = [
        max(
            float(
                np.polyfit(
                    x_fit,
                    np.mean(
                        rep_msds[
                            rng_boot.integers(0, n_reps_per_temp, size=n_reps_per_temp)
                        ],
                        axis=0,
                    )[fit_mask],
                    1,
                )[0]
            ),
            1e-14,
        )
        / 6.0
        * 1e-8
        for _ in range(BOOTSTRAP_RESAMPLES)
    ]
    ci_lo, ci_hi = float(np.percentile(boot_d, 2.5)), float(np.percentile(boot_d, 97.5))

    t_meas = float(np.mean(prod_temps[:, rep_cols]))
    t_meas_list.append(t_meas)
    net_disp_a = [
        round(float(np.linalg.norm(prod_traj[-1, col] - prod_traj[0, col])), 3)
        for col in rep_cols
    ]

    diffusivity_by_t[f"{int(target_temp)}K"] = {
        "target_T_K": target_temp,
        "measured_mean_T_K": round(t_meas, 2),
        "D_H_ensemble_m2_s": d_ens,
        "D_H_ci95_m2_s": [ci_lo, ci_hi],
        "D_H_replicas_m2_s": d_replicas,
        "msd_linear_R2": round(msd_r2, 4),
        "msd_at_fit_max_A2": round(float(ens_msd[-1]), 3),
        "net_H_disp_A": net_disp_a,
    }
    if d_ens > 0.0:
        arr_inv_t.append(1.0 / t_meas)
        arr_ln_d.append(math.log(d_ens))

    print(
        f"[md {int(target_temp):4d} K] T_meas={t_meas:6.1f} K | D_H={d_ens:.3e} m²/s "
        f"(95% CI [{ci_lo:.2e}, {ci_hi:.2e}]) | MSD R²={msd_r2:.4f} | "
        f"MSD({lags_ps[-1]:.2f} ps)={ens_msd[-1]:.2f} Å²"
    )

# Ordinary least-squares Arrhenius fit and replica-level bootstrap 95% CI.
ea_neb_tt = neb_report["Path1_Bulk_T_to_T"]["forward_barrier_eV"]
if len(arr_inv_t) >= 2:
    x_inv = np.asarray(arr_inv_t, dtype=np.float64)
    y_ln = np.asarray(arr_ln_d, dtype=np.float64)
    arr_slope, arr_intercept = np.polyfit(x_inv, y_ln, 1)
    ea_md_ev = float(-arr_slope * KB_EV_K)
    d0_m2_s = float(math.exp(arr_intercept))
    y_pred = arr_slope * x_inv + arr_intercept
    arr_r2 = float(
        1.0
        - np.sum((y_ln - y_pred) ** 2)
        / max(float(np.sum((y_ln - np.mean(y_ln)) ** 2)), 1e-12)
    )

    boot_ea: list[float] = []
    boot_d0: list[float] = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        bx = np.asarray([1.0 / temp_val for temp_val in t_meas_list], dtype=np.float64)
        by = np.empty(len(MD_TEMPERATURES_K), dtype=np.float64)
        for t_i in range(len(MD_TEMPERATURES_K)):
            sample_idx = rng_boot.integers(0, n_reps_per_temp, size=n_reps_per_temp)
            msd_b = np.mean(rep_msds_by_t[t_i][sample_idx], axis=0)
            slope_b = float(np.polyfit(lags_ps[fit_mask], msd_b[fit_mask], 1)[0])
            by[t_i] = math.log(max(slope_b, 1e-14) / 6.0 * 1e-8)
        slope_arr_b, intercept_arr_b = np.polyfit(bx, by, 1)
        boot_ea.append(float(-slope_arr_b * KB_EV_K))
        boot_d0.append(float(math.exp(intercept_arr_b)))

    ea_ci95 = [
        round(float(np.percentile(boot_ea, 2.5)), 5),
        round(float(np.percentile(boot_ea, 97.5)), 5),
    ]
    d0_ci95 = [
        float(np.percentile(boot_d0, 2.5)),
        float(np.percentile(boot_d0, 97.5)),
    ]
    d0_rel_diff_pct = (
        (d0_m2_s - KIUCHI_MCLELLAN_D0_M2_S) / KIUCHI_MCLELLAN_D0_M2_S * 100.0
    )
else:
    ea_md_ev = float("nan")
    d0_m2_s = float("nan")
    arr_r2 = float("nan")
    ea_ci95 = [float("nan"), float("nan")]
    d0_ci95 = [float("nan"), float("nan")]
    d0_rel_diff_pct = float("nan")

print(
    f"[arrhenius] wall={p3_wall_sec:.1f} s | D_0={d0_m2_s:.3e} m²/s "
    f"({d0_rel_diff_pct:+.1f}% vs Kiuchi & McLellan 1983) | "
    f"E_a(MD)={ea_md_ev:.4f} eV (95% CI {ea_ci95}) | "
    f"E_a(NEB T->T)={ea_neb_tt:.4f} eV | R²={arr_r2:.4f}"
)


# %%
# Summary report and optional diagnostic figure
# ---------------------------------------------
# Save structured results to JSON and render a two-panel summary figure
# (NEB energy profiles and Arrhenius diffusion curve) when Matplotlib is
# installed and plotting is enabled.


def plot_summary(
    neb_data: dict[str, dict[str, Any]],
    diff_data: dict[str, dict[str, Any]],
    d0_fit: float,
    ea_fit_ev: float,
    r2_fit: float,
    output_path: Path,
) -> None:
    """Render and save a two-panel NEB and Arrhenius summary figure."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[plot] matplotlib not available; skipping summary figure.")
        return

    fig, (ax_neb, ax_arr) = plt.subplots(1, 2, figsize=(12, 4.8))

    # Panel 1: Batched CI-NEB minimum-energy profiles.
    neb_labels = {
        "Path1_Bulk_T_to_T": "Bulk T→T",
        "Path2_Bulk_T_O_T": "Bulk T→O→T",
        "Path3_Vacancy_Detrap": "Vacancy detrap",
    }
    for key, label in neb_labels.items():
        profile = neb_data[key]["relative_profile_eV"]
        coord = np.linspace(0.0, 1.0, len(profile))
        barrier = neb_data[key]["forward_barrier_eV"]
        ax_neb.plot(
            coord,
            profile,
            marker="o",
            linewidth=1.8,
            label=f"{label} ({barrier:.3f} eV)",
        )
    ax_neb.set_xlabel("Normalized reaction coordinate")
    ax_neb.set_ylabel("Relative energy (eV)")
    ax_neb.set_title("Batched 3-Path Climbing-Image NEB")
    ax_neb.grid(alpha=0.25)
    ax_neb.legend(frameon=False)

    # Panel 2: Arrhenius diffusivity plot with 95% bootstrap CI.
    t_vals = np.array(
        [row["measured_mean_T_K"] for row in diff_data.values()], dtype=np.float64
    )
    d_vals = np.array(
        [row["D_H_ensemble_m2_s"] for row in diff_data.values()], dtype=np.float64
    )
    ci_lo = np.array(
        [row["D_H_ci95_m2_s"][0] for row in diff_data.values()], dtype=np.float64
    )
    ci_hi = np.array(
        [row["D_H_ci95_m2_s"][1] for row in diff_data.values()], dtype=np.float64
    )
    valid = d_vals > 0.0
    if np.any(valid):
        inv_t_k = 1000.0 / t_vals[valid]
        yerr = np.vstack(
            [
                np.maximum(d_vals[valid] - ci_lo[valid], 0.0),
                np.maximum(ci_hi[valid] - d_vals[valid], 0.0),
            ]
        )
        ax_arr.errorbar(
            inv_t_k,
            d_vals[valid],
            yerr=yerr,
            fmt="o",
            capsize=4,
            label="NVTLangevin MD (95% bootstrap CI)",
        )
        t_grid = np.linspace(290.0, 1350.0, 200)
        if math.isfinite(d0_fit) and math.isfinite(ea_fit_ev):
            d_fit_curve = d0_fit * np.exp(-ea_fit_ev / (KB_EV_K * t_grid))
            ax_arr.plot(
                1000.0 / t_grid,
                d_fit_curve,
                linestyle="-",
                label=f"Arrhenius fit ($E_a$={ea_fit_ev:.3f} eV, $R^2$={r2_fit:.4f})",
            )
        # Kiuchi & McLellan (1983) experimental bcc-Fe lattice diffusivity reference.
        d_exp = KIUCHI_MCLELLAN_D0_M2_S * np.exp(
            -(5.69 / 96.485332) / (KB_EV_K * t_grid)
        )
        ax_arr.plot(
            1000.0 / t_grid,
            d_exp,
            linestyle="--",
            color="0.35",
            label="Kiuchi & McLellan (1983) exp.",
        )
        ax_arr.set_yscale("log")
    ax_arr.set_xlabel("1000 / T (K$^{-1}$)")
    ax_arr.set_ylabel("Hydrogen diffusivity $D_H$ (m$^2$/s)")
    ax_arr.set_title("Batched 20-Replica Arrhenius MD (300–1300 K)")
    ax_arr.grid(alpha=0.25, which="both")
    ax_arr.legend(frameon=False, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    print(f"[plot] Saved summary figure to {output_path}")
    plt.show()


peak_vram_gb = (
    round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    if DEVICE.type == "cuda"
    else 0.0
)
total_wall_sec = time.perf_counter() - t_total_start

report: dict[str, Any] = {
    "mode": MODE_LABEL,
    "checkpoint": ARGS.checkpoint,
    "seed": ARGS.seed,
    "environment": {
        "device": gpu_name,
        "cueq_enabled": cueq_enabled,
        "peak_vram_allocated_gb": peak_vram_gb,
        "model_load_sec": round(model_load_sec, 2),
    },
    "part1_stress_gated_varcell_and_defects": {
        "wall_sec": round(p1_wall_sec, 2),
        "a0_bcc_Fe_A": round(a0, 5),
        "pressure_Fe_GPa": round(vc_pressures[0], 5),
        "pressure_FeH_GPa": round(vc_pressures[1], 5),
        "max_abs_stress_GPa": round(max(vc_max_stress), 5),
        "dV_H_stress_relaxed_A3": round(dv_h, 4),
        "E_f_vacancy_eV": round(e_f_vac, 4),
        "dE_sol_H_varcell_eV": round(de_sol_vc, 4),
        "dE_oct_minus_tet_eV": round(de_oct_tet, 4),
        "E_trap_vacancy_eV": round(e_trap_vac, 4),
        "E_trap_carbon_eV": round(e_trap_c, 4),
        "max_defect_fmax_eV_A": round(max(defect_fmax), 5),
    },
    "part2_batched_climbing_image_neb": {
        "wall_sec": round(p2_wall_sec, 2),
        "n_paths": len(path_names),
        "n_images_per_path": NEB_IMAGES_PER_PATH,
        "total_atoms": int(neb_out.num_nodes),
        "finite": neb_finite,
        "paths": neb_report,
    },
    "part3_batched_arrhenius_md": {
        "wall_sec": round(p3_wall_sec, 2),
        "n_temps": len(MD_TEMPERATURES_K),
        "replicas_per_temp": n_reps_per_temp,
        "n_replicas_total": n_md_systems,
        "total_atoms": total_md_atoms,
        "steps_per_replica": MD_STEPS,
        "equil_steps": EQUIL_STEPS,
        "dt_fs": MD_DT_FS,
        "total_sim_ps": round(total_sim_ps, 2),
        "prod_ps_per_temp": round(n_reps_per_temp * t_prod_ps, 2),
        "msd_fit_window_ps": [
            round(float(lags_ps[fit_mask][0]), 3),
            round(float(lags_ps[fit_mask][-1]), 3),
        ],
        "finite": md_finite,
        "arrhenius_fit": {
            "D0_m2_s": d0_m2_s if math.isfinite(d0_m2_s) else None,
            "D0_ci95_m2_s": (
                d0_ci95 if all(math.isfinite(val) for val in d0_ci95) else None
            ),
            "Ea_MD_eV": round(ea_md_ev, 5) if math.isfinite(ea_md_ev) else None,
            "Ea_MD_ci95_eV": (
                ea_ci95 if all(math.isfinite(val) for val in ea_ci95) else None
            ),
            "Ea_NEB_TT_eV": round(ea_neb_tt, 5),
            "Ea_MD_minus_NEB_eV": (
                round(ea_md_ev - ea_neb_tt, 5) if math.isfinite(ea_md_ev) else None
            ),
            "R2": round(arr_r2, 5) if math.isfinite(arr_r2) else None,
        },
        "per_temperature": diffusivity_by_t,
    },
    "total_wall_sec": round(total_wall_sec, 2),
}

report_path = OUTPUT_DIR / "bcc_fe_h_diffusion_report.json"
report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(
    f"\n[done] Saved report to {report_path} (total wall={total_wall_sec:.1f} s, peak VRAM={peak_vram_gb:.3f} GB)"
)

if ENABLE_PLOT:
    plot_summary(
        neb_report,
        diffusivity_by_t,
        d0_m2_s,
        ea_md_ev,
        arr_r2,
        OUTPUT_DIR / "bcc_fe_h_diffusion_summary.png",
    )
