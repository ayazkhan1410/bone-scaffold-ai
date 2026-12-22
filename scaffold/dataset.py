"""Builds the dataset from published and synthetic samples."""

from pathlib import Path

import numpy as np
import pandas as pd

from .design import (
    MATERIALS,
    PORE_RANGE_UM,
    POROSITY_RANGE,
    STRUT_RANGE_UM,
    UNIT_CELLS,
    InputError,
    check_choice,
    check_range,
    gibson_ashby,
)

INPUTS = [
    "material",
    "unit_cell",
    "porosity",
    "pore_size_um",
    "strut_thickness_um",
]
TARGETS = ["elastic_modulus_gpa", "compressive_strength_mpa"]


class DatasetBuilder:
    """Combines both data sources and assigns the train/test split."""

    # Assumed scatter of the synthetic samples. Porosity is absolute, because
    # printed parts differ from the design; the others are log-normal.
    POROSITY_NOISE = 0.015
    MODULUS_NOISE = 0.10
    STRENGTH_NOISE = 0.12

    # Limits for the numeric columns of the published data.
    PUBLISHED_LIMITS = {
        "porosity": POROSITY_RANGE,
        "pore_size_um": PORE_RANGE_UM,
        "strut_thickness_um": STRUT_RANGE_UM,
        "elastic_modulus_gpa": (1e-4, 500),
        "compressive_strength_mpa": (1e-3, 5000),
    }

    def __init__(
        self, data_dir: Path, n_synthetic: int = 2000, seed: int = 42
    ):
        """Set the data folder, sample count and random seed."""
        self.data_dir = Path(data_dir)
        self.n_synthetic = int(
            check_range("Synthetic sample count", n_synthetic, (100, 1e6))
        )
        self.rng = np.random.default_rng(seed)

    def load_published(self) -> pd.DataFrame:
        """Read the published measurements and validate every row."""
        names = ["material", "unit_cell", "source_id", "use_in_training"]
        table = self._read_csv(
            "published_measurements.csv",
            [*names, *self.PUBLISHED_LIMITS, "strength_type"],
        )
        sources = self._read_csv("sources.csv", ["source_id", "study", "doi"])
        citations = {
            s.source_id: f"{s.study}, doi:{s.doi}"
            for s in sources.itertuples()
        }
        options = dict(
            zip(names, (MATERIALS, UNIT_CELLS, citations, ("yes", "no")))
        )
        # Text in a number column becomes NaN, which the range check rejects.
        for column in self.PUBLISHED_LIMITS:
            table[column] = pd.to_numeric(table[column], errors="coerce")

        for index, row in table.iterrows():
            try:
                for column in names:
                    # Store the standard spelling, so "pla" becomes "PLA".
                    table.loc[index, column] = check_choice(
                        column, row[column], options[column]
                    )
                for column, limits in self.PUBLISHED_LIMITS.items():
                    check_range(column, row[column], limits)
            except InputError as error:
                raise InputError(
                    f"published_measurements.csv, line {index + 2}: {error}"
                ) from None
        table["origin"] = "published"
        table["split"] = "published"
        table["source"] = table.source_id.map(citations)
        return table

    def _read_csv(self, name: str, required: list[str]) -> pd.DataFrame:
        """Read a data file and check that it has rows and every column."""
        try:
            table = pd.read_csv(self.data_dir / name)
        except (pd.errors.ParserError, UnicodeDecodeError) as error:
            raise InputError(f"{name} is not a valid CSV: {error}") from None
        except pd.errors.EmptyDataError:
            raise InputError(f"{name} is empty.") from None
        missing = [c for c in required if c not in table.columns]
        if missing:
            raise InputError(f"{name} has no column: {', '.join(missing)}.")
        if table.empty:
            raise InputError(f"{name} has no rows.")
        return table

    def make_synthetic(self) -> pd.DataFrame:
        """Create the synthetic rows and assign them to the splits."""
        batches, kept = [], 0
        while kept < self.n_synthetic:
            batch = self._sample_batch(self.n_synthetic)
            batches.append(batch)
            kept += len(batch)
        table = (
            pd.concat(batches, ignore_index=True)
            .iloc[: self.n_synthetic]
            .copy()
        )
        table["source_id"] = "synthetic"
        table["use_in_training"] = "yes"
        table["strength_type"] = "model"
        table["origin"] = "synthetic"
        table["source"] = (
            "Gibson-Ashby model with random noise (see DATASET.md)"
        )
        # Validation is for early stopping and model choice; test is held out.
        table["split"] = self.rng.choice(
            ["train", "validation", "test"], len(table), p=[0.70, 0.15, 0.15]
        )
        return table

    def _sample_batch(self, size: int) -> pd.DataFrame:
        """Make random designs with noisy Gibson-Ashby properties."""
        rng = self.rng
        table = pd.DataFrame(
            {
                "material": rng.choice(list(MATERIALS), size),
                "unit_cell": rng.choice(list(UNIT_CELLS), size),
                "pore_size_um": rng.uniform(*PORE_RANGE_UM, size).round(0),
                "strut_thickness_um": rng.uniform(*STRUT_RANGE_UM, size).round(
                    0
                ),
            }
        )
        table["porosity"] = np.nan
        for name, cell in UNIT_CELLS.items():
            rows = table.unit_cell == name
            table.loc[rows, "porosity"] = cell.porosity(
                table.pore_size_um[rows], table.strut_thickness_um[rows]
            )
        table["porosity"] = (
            table.porosity + rng.normal(0, self.POROSITY_NOISE, size)
        ).round(4)
        table = table[table.porosity.between(*POROSITY_RANGE)].reset_index(
            drop=True
        )

        for (material, cell), rows in table.groupby(
            ["material", "unit_cell"]
        ).groups.items():
            modulus, strength = gibson_ashby(
                MATERIALS[material], UNIT_CELLS[cell], table.porosity[rows]
            )
            table.loc[rows, TARGETS[0]] = modulus
            table.loc[rows, TARGETS[1]] = strength
        table[TARGETS[0]] *= np.exp(
            rng.normal(0, self.MODULUS_NOISE, len(table))
        )
        table[TARGETS[1]] *= np.exp(
            rng.normal(0, self.STRENGTH_NOISE, len(table))
        )
        return table

    def build(self) -> pd.DataFrame:
        """Return the published rows followed by the synthetic rows."""
        columns = [
            "origin",
            "split",
            "source_id",
            *INPUTS,
            *TARGETS,
            "strength_type",
            "use_in_training",
            "source",
        ]
        return pd.concat(
            [self.load_published(), self.make_synthetic()], ignore_index=True
        )[columns]
