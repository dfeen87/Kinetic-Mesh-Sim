"""Fault injection helpers and strict validation for Kinetic-Mesh-Sim (V2).

Supports modular TENG cell open/short isolation, piezoelectric cluster element faults,
sweat/humidity spikes, cracked conductive bus segments, corroded/disconnected ankle
couplers, and ground transfer-board contamination. Unknown bus identifiers and
out-of-range environmental overrides fail loudly with ValueError.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Dict, List, Literal, Optional, Sequence

from kinetic_mesh.models import MotionProfile, VALID_BUS_NAMES

FaultMode = Literal["open", "short"]


def _validate_bus_name(bus_name: str) -> str:
    if bus_name not in VALID_BUS_NAMES:
        raise ValueError(
            f"Unknown conductive bus name '{bus_name}'. Valid buses: {sorted(VALID_BUS_NAMES)}"
        )
    return bus_name


def _validate_optional_unit(value: Optional[float], label: str) -> Optional[float]:
    if value is None:
        return None
    fval = float(value)
    if not math.isfinite(fval) or not 0.0 <= fval <= 1.0:
        raise ValueError(f"{label} must lie in [0.0, 1.0] and be finite, got {value!r}")
    return fval


@dataclass(frozen=True)
class TengCellFault:
    """Single modular triboelectric cell fault targeted for PMU/collector isolation."""

    zone: str
    cell_index: int
    mode: FaultMode = "short"

    def __post_init__(self) -> None:
        if self.cell_index < 0:
            raise ValueError(f"cell_index must be >= 0, got {self.cell_index}")
        if self.mode not in ("open", "short"):
            raise ValueError(f"Unsupported TENG fault mode: {self.mode}")


@dataclass(frozen=True)
class PiezoElementFault:
    """Localized element failure inside a series-parallel piezoelectric cluster."""

    zone: str
    failed_elements: int = 1

    def __post_init__(self) -> None:
        if self.failed_elements < 0:
            raise ValueError(f"failed_elements must be >= 0, got {self.failed_elements}")


@dataclass(frozen=True)
class FaultConfig:
    """Aggregate fault configuration injected across the 5-layer wearable mesh."""

    disabled_teng_cells: List[TengCellFault] = field(default_factory=list)
    piezo_faults: List[PiezoElementFault] = field(default_factory=list)
    cracked_buses: List[str] = field(default_factory=list)
    bus_crack_severity: float = 1.0
    ankle_coupler_disconnected: bool = False
    ankle_coupler_corrosion_ohm: float = 0.0
    board_dirt_level: float = 0.0
    board_moisture_level: float = 0.0
    alignment_error: float = 0.0
    humidity_override: Optional[float] = None
    sweat_override: Optional[float] = None

    def __post_init__(self) -> None:
        for bus_name in self.cracked_buses:
            _validate_bus_name(bus_name)
        if not math.isfinite(self.bus_crack_severity) or not 0.0 <= self.bus_crack_severity <= 1.0:
            raise ValueError("bus_crack_severity must be finite and lie in [0.0, 1.0]")
        if not math.isfinite(self.ankle_coupler_corrosion_ohm) or self.ankle_coupler_corrosion_ohm < 0.0:
            raise ValueError("ankle_coupler_corrosion_ohm must be finite and >= 0.0")
        for attr in ("board_dirt_level", "board_moisture_level", "alignment_error"):
            val = float(getattr(self, attr))
            if not math.isfinite(val) or not 0.0 <= val <= 1.0:
                raise ValueError(f"{attr} must be finite and lie in [0.0, 1.0], got {val}")
        _validate_optional_unit(self.humidity_override, "humidity_override")
        _validate_optional_unit(self.sweat_override, "sweat_override")

    def describe(self) -> List[str]:
        """Return human-readable descriptions of active faults."""
        items: List[str] = []
        for fault in self.disabled_teng_cells:
            items.append(
                f"TENG cell fault: zone={fault.zone}, cell={fault.cell_index}, mode={fault.mode} (isolated)"
            )
        for pfault in self.piezo_faults:
            items.append(
                f"Piezo cluster fault: zone={pfault.zone}, failed_elements={pfault.failed_elements}"
            )
        if self.cracked_buses:
            items.append(
                f"Conductive bus crack: buses={','.join(self.cracked_buses)} "
                f"(severity={self.bus_crack_severity:.2f})"
            )
        if self.ankle_coupler_disconnected:
            items.append("Ankle coupler fault: disconnected (suit-to-shoe path open)")
        elif self.ankle_coupler_corrosion_ohm > 0.0:
            items.append(
                f"Ankle coupler corrosion: +{self.ankle_coupler_corrosion_ohm:.1f} ohm contact resistance"
            )
        if self.board_dirt_level > 0.05 or self.board_moisture_level > 0.05:
            items.append(
                f"Transfer board contamination: dirt={self.board_dirt_level:.2f}, "
                f"moisture={self.board_moisture_level:.2f}"
            )
        if self.humidity_override is not None or self.sweat_override is not None:
            items.append(
                f"Moisture spike override: humidity={self.humidity_override}, sweat={self.sweat_override}"
            )
        return items

    @classmethod
    def from_dict(cls, raw: Optional[Dict[str, object]]) -> "FaultConfig":
        """Parse a YAML/dict fault block into a validated FaultConfig."""
        if not raw:
            return cls()
        teng_raw = raw.get("disabled_teng_cells") or []
        teng_cells: List[TengCellFault] = []
        for entry in teng_raw:  # type: ignore[union-attr]
            if isinstance(entry, dict):
                teng_cells.append(
                    TengCellFault(
                        zone=str(entry["zone"]),
                        cell_index=int(entry["cell_index"]),
                        mode=str(entry.get("mode", "short")),  # type: ignore[arg-type]
                    )
                )
        piezo_raw = raw.get("piezo_faults") or []
        piezo_faults: List[PiezoElementFault] = []
        for entry in piezo_raw:  # type: ignore[union-attr]
            if isinstance(entry, dict):
                piezo_faults.append(
                    PiezoElementFault(
                        zone=str(entry["zone"]),
                        failed_elements=int(entry.get("failed_elements", 1)),
                    )
                )

        humidity_val = None
        for key in ("humidity_override", "humidity", "humidity_rh"):
            if key in raw and raw[key] is not None:
                humidity_val = float(raw[key])  # type: ignore[arg-type]
                break

        sweat_val = None
        for key in ("sweat_override", "sweat_factor", "sweat_level", "sweat"):
            if key in raw and raw[key] is not None:
                sweat_val = float(raw[key])  # type: ignore[arg-type]
                break

        cracked_raw = raw.get("cracked_buses") or []
        cracked_buses = [_validate_bus_name(str(b)) for b in cracked_raw]  # type: ignore[union-attr]

        return cls(
            disabled_teng_cells=teng_cells,
            piezo_faults=piezo_faults,
            cracked_buses=cracked_buses,
            bus_crack_severity=float(raw.get("bus_crack_severity", 1.0)),  # type: ignore[arg-type]
            ankle_coupler_disconnected=bool(raw.get("ankle_coupler_disconnected", False)),
            ankle_coupler_corrosion_ohm=float(raw.get("ankle_coupler_corrosion_ohm", 0.0)),  # type: ignore[arg-type]
            board_dirt_level=float(raw.get("board_dirt_level", 0.0)),  # type: ignore[arg-type]
            board_moisture_level=float(raw.get("board_moisture_level", 0.0)),  # type: ignore[arg-type]
            alignment_error=float(raw.get("alignment_error", 0.0)),  # type: ignore[arg-type]
            humidity_override=humidity_val,
            sweat_override=sweat_val,
        )


def parse_teng_fault_spec(spec: str) -> TengCellFault:
    """Parse CLI fault notation `zone:cell_index[:open|short]`."""
    parts = [p.strip() for p in spec.split(":")]
    if len(parts) not in (2, 3):
        raise ValueError(
            f"Invalid TENG fault spec '{spec}'. Expected 'zone:cell_index' or 'zone:cell_index:mode'."
        )
    zone = parts[0]
    cell_index = int(parts[1])
    mode: FaultMode = "short"
    if len(parts) == 3:
        if parts[2] not in ("open", "short"):
            raise ValueError(f"TENG fault mode must be 'open' or 'short', got '{parts[2]}'")
        mode = parts[2]  # type: ignore[assignment]
    return TengCellFault(zone=zone, cell_index=cell_index, mode=mode)


def inject_teng_cell_fault(
    faults: Optional[FaultConfig],
    zone: str,
    cell_index: int = 0,
    mode: FaultMode = "short",
) -> FaultConfig:
    """Return a new FaultConfig with a modular TENG cell open/short fault added."""
    base = faults or FaultConfig()
    existing = list(base.disabled_teng_cells)
    existing.append(TengCellFault(zone=zone, cell_index=cell_index, mode=mode))
    return replace(base, disabled_teng_cells=existing)


def inject_piezo_element_fault(
    faults: Optional[FaultConfig],
    zone: str,
    failed_elements: int = 1,
) -> FaultConfig:
    """Return a new FaultConfig with localized piezo element failures in a zone."""
    base = faults or FaultConfig()
    existing = list(base.piezo_faults)
    existing.append(PiezoElementFault(zone=zone, failed_elements=failed_elements))
    return replace(base, piezo_faults=existing)


def inject_sweat_humidity_spike(
    profile: MotionProfile,
    humidity_rh: float = 0.92,
    sweat_level: float = 0.90,
) -> MotionProfile:
    """Return a copy of MotionProfile with validated elevated humidity and sweat saturation."""
    _validate_optional_unit(humidity_rh, "humidity_rh")
    _validate_optional_unit(sweat_level, "sweat_level")
    return replace(profile, humidity_rh=humidity_rh, sweat_level=sweat_level)


def inject_cracked_bus(
    faults: Optional[FaultConfig],
    bus_name: str = "left_leg_bus",
    severity: float = 1.0,
) -> FaultConfig:
    """Return a new FaultConfig with a validated cracked or severed conductive bus segment."""
    _validate_bus_name(bus_name)
    base = faults or FaultConfig()
    buses = list(base.cracked_buses)
    if bus_name not in buses:
        buses.append(bus_name)
    return replace(base, cracked_buses=buses, bus_crack_severity=severity)


def inject_ankle_coupler_disconnect(
    faults: Optional[FaultConfig],
    disconnected: bool = True,
    corrosion_ohm: float = 0.0,
) -> FaultConfig:
    """Return a new FaultConfig simulating ankle/shoe-collar coupler failure or corrosion."""
    base = faults or FaultConfig()
    return replace(
        base,
        ankle_coupler_disconnected=disconnected,
        ankle_coupler_corrosion_ohm=corrosion_ohm,
    )


def inject_board_contamination(
    faults: Optional[FaultConfig],
    dirt_level: float = 0.35,
    moisture_level: float = 0.30,
    alignment_error: float = 0.15,
) -> FaultConfig:
    """Return a new FaultConfig simulating dirty, damp, or misaligned transfer pads."""
    base = faults or FaultConfig()
    return replace(
        base,
        board_dirt_level=dirt_level,
        board_moisture_level=moisture_level,
        alignment_error=alignment_error,
    )


def merge_fault_lists(base: FaultConfig, extra_teng_specs: Sequence[str]) -> FaultConfig:
    """Append CLI TENG fault specs onto an existing FaultConfig."""
    updated = base
    for spec in extra_teng_specs:
        parsed = parse_teng_fault_spec(spec)
        updated = inject_teng_cell_fault(
            updated, zone=parsed.zone, cell_index=parsed.cell_index, mode=parsed.mode
        )
    return updated
