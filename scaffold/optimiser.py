"""Searches for porous scaffolds that match the stiffness of bone."""

import numpy as np
import pandas as pd

from .dataset import TARGETS
from .design import (
    MATERIALS,
    PORE_RANGE_UM,
    POROSITY_RANGE,
    STRUT_RANGE_UM,
    UNIT_CELLS,
    BoneTarget,
    InputError,
    check_choice,
    check_range,
)
from .models import BaseModel


class DesignOptimiser:
    """Coarse grid search, then a finer search near the best designs.

    Porosity always follows from the geometry, so every candidate can
    actually be built. A design qualifies when its predicted stiffness lies
    inside the bone range and its predicted strength is well above the
    minimum. Qualifying designs are ranked by porosity; ties go to the
    stiffness closest to the middle of the bone range.
    """

    GRID_STEP_UM = 20
    FINE_STEP_UM = 5
    # Predictions are uncertain, so a design on the edge of a limit is unsafe.
    # Stiffness must clear both ends of the range by this share of its value.
    STIFFNESS_MARGIN = 0.15
    # Published titanium scaffolds were up to 3 times weaker than predicted.
    STRENGTH_SAFETY_FACTOR = 3.0

    def __init__(
        self,
        model: BaseModel,
        target: BoneTarget,
        pore_range=(300.0, 900.0),
        strut_range=(200.0, 800.0),
        min_strength_mpa: float | None = None,
        materials=None,
        published: pd.DataFrame | None = None,
    ):
        """Store the search limits, rejecting any outside the design space."""
        self.model, self.target, self.published = model, target, published
        self.pore_range = self._check_limits(
            "Pore size", pore_range, PORE_RANGE_UM
        )
        self.strut_range = self._check_limits(
            "Strut thickness", strut_range, STRUT_RANGE_UM
        )
        minimum = (
            target.strength_mpa[0]
            if min_strength_mpa is None
            else min_strength_mpa
        )
        self.min_strength = check_range(
            "Minimum strength", minimum, (0, 1000), " MPa"
        )
        # A set would lose the order; dict.fromkeys only drops repeats.
        self.materials = list(
            dict.fromkeys(
                check_choice("material", m, MATERIALS)
                for m in materials or MATERIALS
            )
        )

    @staticmethod
    def _check_limits(label, limits, allowed):
        """Check a (minimum, maximum) pair."""
        low, high = (check_range(label, v, allowed, " um") for v in limits)
        if low > high:
            raise InputError(
                f"{label}: the minimum ({low:g}) is above the maximum "
                f"({high:g})."
            )
        return low, high

    @staticmethod
    def _steps(low, high, step):
        """Evenly spaced values that always include the upper limit."""
        return np.unique(np.append(np.arange(low, high, step), high))

    def _candidates(self, material, cell, pores, struts) -> pd.DataFrame:
        """Every buildable combination of the given pore sizes and struts."""
        pore, strut = (g.ravel() for g in np.meshgrid(pores, struts))
        table = pd.DataFrame(
            {
                "material": material,
                "unit_cell": cell,
                "porosity": UNIT_CELLS[cell].porosity(pore, strut),
                "pore_size_um": pore,
                "strut_thickness_um": strut,
            }
        )
        return table[table.porosity.between(*POROSITY_RANGE)]

    def _score(self, table: pd.DataFrame) -> pd.DataFrame:
        """Predict properties and mark the designs that meet the targets."""
        table = table.reset_index(drop=True)
        table[TARGETS] = self.model.predict(table)
        low, high = self.target.modulus_gpa
        # A narrow range gets a smaller margin, so it never closes completely.
        margin = min(1 + self.STIFFNESS_MARGIN, (high / low) ** 0.25)
        modulus, strength = table[TARGETS[0]], table[TARGETS[1]]
        table["qualifies"] = modulus.between(low * margin, high / margin) & (
            strength >= self.min_strength * self.STRENGTH_SAFETY_FACTOR
        )
        table["stiffness_gap"] = np.abs(
            np.log10(modulus / np.sqrt(low * high))
        )
        return table

    @staticmethod
    def _rank(table: pd.DataFrame) -> pd.DataFrame:
        """Sort by porosity (nearest 1%), then by stiffness match."""
        order = table.assign(rounded=table.porosity.round(2))
        order = order.sort_values(
            ["rounded", "stiffness_gap"], ascending=[False, True]
        )
        return order.drop(columns="rounded")

    def search(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return the best designs and every design on the grid."""
        # Coarse search over the whole space, scored in one call for speed.
        grid = [
            self._candidates(
                m,
                c,
                self._steps(*self.pore_range, self.GRID_STEP_UM),
                self._steps(*self.strut_range, self.GRID_STEP_UM),
            )
            for m in self.materials
            for c in UNIT_CELLS
        ]
        grid = self._score(pd.concat(grid))

        # Finer search around the best design of each material and unit cell.
        nearby = []
        for (material, cell), group in grid[grid.qualifies].groupby(
            ["material", "unit_cell"]
        ):
            best = self._rank(group).iloc[0]
            axes = []
            for value, limits in (
                (best.pore_size_um, self.pore_range),
                (best.strut_thickness_um, self.strut_range),
            ):
                around = np.arange(
                    value - self.GRID_STEP_UM,
                    value + self.GRID_STEP_UM + 1,
                    self.FINE_STEP_UM,
                )
                axes.append(np.unique(np.clip(around, *limits)))
            nearby.append(self._candidates(material, cell, *axes))
        if not nearby:
            return grid[grid.qualifies], grid

        fine = self._score(pd.concat(nearby))
        best = (
            self._rank(fine[fine.qualifies])
            .groupby(["material", "unit_cell"])
            .head(1)
        )
        best = best.drop(columns=["qualifies", "stiffness_gap"]).reset_index(
            drop=True
        )
        best.insert(0, "rank", best.index + 1)
        if self.published is not None:
            best["tested_nearby"] = [
                self._tested_nearby(d) for d in best.itertuples()
            ]
        return best, grid

    def _tested_nearby(self, design) -> str:
        """Say if a similar design was tested, within 5 porosity points."""
        p = self.published
        same = p[
            (p.material == design.material) & (p.unit_cell == design.unit_cell)
        ]
        return (
            "yes"
            if ((same.porosity - design.porosity).abs() <= 0.05).any()
            else "no"
        )
