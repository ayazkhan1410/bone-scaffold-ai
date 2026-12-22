"""Scaffold designs, the materials and unit cells they use, and their geometry.

Every constant that comes from a paper names its source_id in data/sources.csv.
"""

from dataclasses import dataclass

import numpy as np

# Design space covered by the tool: (minimum, maximum).
POROSITY_RANGE = (0.40, 0.90)
PORE_RANGE_UM = (200.0, 1500.0)
STRUT_RANGE_UM = (150.0, 800.0)

# Gibson-Ashby strength law for open-cell solids, with textbook constants:
# strength = 0.3 * solid strength * density^1.5
STRENGTH_COEFFICIENT = 0.3
STRENGTH_EXPONENT = 1.5

# The stiffness constants below come from this study, so comparing predictions
# with its measurements is not an independent test.
CALIBRATION_STUDY = "piffaut2026"


class InputError(ValueError):
    """A problem with the user's input or data file, worth showing as is."""


@dataclass(frozen=True)
class Material:
    """A solid material and the properties it has with no pores."""

    name: str
    solid_modulus_gpa: float
    solid_strength_mpa: float


@dataclass(frozen=True)
class UnitCell:
    """A repeating cell.

    Sheet cells use m1 and m2; the cubic strut cell has neither.
    """

    name: str
    # Gibson-Ashby stiffness: E = coefficient * E_solid * density^exponent
    stiffness_coefficient: float
    stiffness_exponent: float
    # Sheet geometry: relative density = m1 * wall / cell size
    #                 pore size = m2 * cell size - wall
    m1: float | None = None
    m2: float | None = None

    def porosity(self, pore_um, strut_um):
        """Porosity fixed by the geometry. Works on numbers and on arrays."""
        pore, strut = np.asarray(pore_um, float), np.asarray(strut_um, float)
        if self.m1 is None:
            # Square struts along the edges of a cube; reproduces ahmadi2015
            # within 1 point.
            ratio = strut / (pore + strut)
            return 1 - (3 * ratio**2 - 2 * ratio**3)
        cell_size = (pore + strut) / self.m2
        return 1 - self.m1 * strut / cell_size


@dataclass(frozen=True)
class BoneTarget:
    """The stiffness and strength range of one type of bone."""

    name: str
    modulus_gpa: tuple[float, float]
    strength_mpa: tuple[float, float]


MATERIALS = {
    m.name: m
    for m in (
        # Modulus and compressive yield: zaharin2018.
        Material("Ti6Al4V", 109.0, 960.0),
        # Modulus: piffaut2026. Strength: an assumed typical value.
        Material("PLA", 2.175, 60.0),
        # rezania2022, filament with 20% HA tested in tension.
        Material("PCL-HA", 0.341, 9.13),
    )
}

UNIT_CELLS = {
    c.name: c
    for c in (
        UnitCell("cubic", 1.0, 2.0),  # textbook open-cell values
        UnitCell("gyroid", 0.651, 1.74, m1=3.09, m2=0.50),  # piffaut2026
        UnitCell("diamond", 0.918, 1.91, m1=3.84, m2=0.50),  # piffaut2026
        UnitCell("primitive", 0.609, 2.04, m1=2.35, m2=0.94),  # piffaut2026
    )
}

# Ranges quoted in zaharin2018.
BONE_TARGETS = {
    b.name: b
    for b in (
        BoneTarget("trabecular", (0.2, 2.0), (2.0, 80.0)),
        BoneTarget("cortical", (4.0, 30.0), (20.0, 190.0)),
    )
}


def gibson_ashby(material: Material, cell: UnitCell, porosity):
    """Return modulus (GPa) and strength (MPa) from the formula."""
    density = 1 - np.asarray(porosity, float)
    modulus = (
        material.solid_modulus_gpa
        * cell.stiffness_coefficient
        * density**cell.stiffness_exponent
    )
    strength = (
        material.solid_strength_mpa
        * STRENGTH_COEFFICIENT
        * density**STRENGTH_EXPONENT
    )
    return modulus, strength


def check_choice(label: str, value: str, options) -> str:
    """Match a name ignoring case, or list the valid names."""
    for option in options:
        if str(value).strip().lower() == option.lower():
            return option
    raise InputError(
        f"Unknown {label} '{value}'. Choose from: {', '.join(options)}."
    )


def check_range(
    label: str, value: float, limits: tuple[float, float], unit: str = ""
) -> float:
    """Reject anything outside the limits, including NaN and infinity."""
    low, high = limits
    if not low <= value <= high:
        raise InputError(
            f"{label} must be between {low:g} and {high:g}{unit}; got "
            f"{value:g}."
        )
    return float(value)


@dataclass(frozen=True)
class ScaffoldDesign:
    """One validated scaffold design.

    Leave porosity out to derive it from the geometry.
    """

    material: str
    unit_cell: str
    pore_size_um: float
    strut_thickness_um: float
    porosity: float | None = None

    def __post_init__(self):
        """Validate every value as soon as the design is created."""

        def put(field, value):
            """Store a cleaned value on this frozen object."""
            # The accepted way to set a field on a frozen dataclass.
            object.__setattr__(self, field, value)

        put("material", check_choice("material", self.material, MATERIALS))
        put("unit_cell", check_choice("unit cell", self.unit_cell, UNIT_CELLS))
        put(
            "pore_size_um",
            check_range("Pore size", self.pore_size_um, PORE_RANGE_UM, " um"),
        )
        put(
            "strut_thickness_um",
            check_range(
                "Strut thickness",
                self.strut_thickness_um,
                STRUT_RANGE_UM,
                " um",
            ),
        )
        if self.porosity is None:
            label = "Porosity from this pore size and strut thickness"
            put(
                "porosity",
                check_range(label, self.geometric_porosity, POROSITY_RANGE),
            )
        else:
            put(
                "porosity",
                check_range(
                    "Porosity (as a fraction)", self.porosity, POROSITY_RANGE
                ),
            )

    @property
    def geometric_porosity(self) -> float:
        """Porosity implied by the pore size and strut thickness."""
        cell = UNIT_CELLS[self.unit_cell]
        porosity = float(
            cell.porosity(self.pore_size_um, self.strut_thickness_um)
        )
        # Walls thick enough to merge leave a solid block, never below zero.
        return max(0.0, porosity)

    def as_record(self) -> dict:
        """Return the design as a dictionary, ready to become a table row."""
        return {
            "material": self.material,
            "unit_cell": self.unit_cell,
            "porosity": self.porosity,
            "pore_size_um": self.pore_size_um,
            "strut_thickness_um": self.strut_thickness_um,
        }
