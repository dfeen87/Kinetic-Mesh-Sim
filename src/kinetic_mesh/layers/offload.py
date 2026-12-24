"""Layer 5: Ground transfer board (Direct-Contact vs. Inductive) & regulated output (V2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from kinetic_mesh.failure_modes import FaultConfig
from kinetic_mesh.models import (
    EnergyConservationError,
    OffloadMode,
    validate_finite_non_negative,
)


DIRECT_BASE_COUPLING_EFF = 0.91
INDUCTIVE_BASE_COUPLING_EFF = 0.68
INTAKE_PROTECTION_EFF = 0.98
DC_DC_REGULATOR_EFF = 0.89
OPTIONAL_MICRO_INVERTER_EFF = 0.85


@dataclass(frozen=True)
class OffloadOutput:
    """Transfer board intake and regulated rail output metrics."""

    mode: OffloadMode
    storage_input_j: float
    transfer_intake_j: float
    regulated_output_j: float
    intake_efficiency: float
    regulation_efficiency: float
    notes: List[str]


def simulate_ground_offload(
    offload_delivered_j: float,
    mode: OffloadMode = "direct",
    faults: FaultConfig | None = None,
    ac_output: bool = False,
) -> OffloadOutput:
    """Simulate energy transfer from footwear storage onto the ground transfer board."""
    active_faults = faults or FaultConfig()
    safe_in = validate_finite_non_negative(offload_delivered_j, "offload.storage_input_j")
    notes: List[str] = []

    if mode == "direct":
        dirt_factor = max(0.15, 1.0 - 0.55 * active_faults.board_dirt_level)
        moisture_factor = max(0.25, 1.0 - 0.35 * active_faults.board_moisture_level)
        align_factor = max(0.20, 1.0 - 0.40 * active_faults.alignment_error)
        coupling_eff = DIRECT_BASE_COUPLING_EFF * dirt_factor * moisture_factor * align_factor
        if active_faults.board_dirt_level > 0.08 or active_faults.board_moisture_level > 0.08:
            notes.append(
                f"Direct-contact pads degraded by dirt={active_faults.board_dirt_level:.2f} and "
                f"moisture={active_faults.board_moisture_level:.2f} (coupling={coupling_eff:.2f})."
            )
    elif mode == "inductive":
        align_factor = max(0.25, 1.0 - 0.45 * active_faults.alignment_error)
        coupling_eff = INDUCTIVE_BASE_COUPLING_EFF * align_factor
        notes.append(
            "Inductive coil transfer: sealed against pad dirt/moisture with resonant conversion loss."
        )
    else:
        raise ValueError(f"Unsupported offload mode '{mode}'. Choose 'direct' or 'inductive'.")

    intake_eff = coupling_eff * INTAKE_PROTECTION_EFF
    reg_eff = DC_DC_REGULATOR_EFF * (OPTIONAL_MICRO_INVERTER_EFF if ac_output else 1.0)
    if not (0.0 <= intake_eff <= 1.0) or not (0.0 <= reg_eff <= 1.0):
        raise EnergyConservationError("Offload efficiency exceeded [0.0, 1.0]")

    transfer_intake_j = safe_in * intake_eff
    regulated_output_j = transfer_intake_j * reg_eff

    return OffloadOutput(
        mode=mode,
        storage_input_j=safe_in,
        transfer_intake_j=transfer_intake_j,
        regulated_output_j=regulated_output_j,
        intake_efficiency=intake_eff,
        regulation_efficiency=reg_eff,
        notes=notes,
    )
