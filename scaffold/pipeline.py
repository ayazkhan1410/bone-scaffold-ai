"""Runs the whole project, from building the data to drawing charts."""

import hashlib
import json
from pathlib import Path

import pandas as pd

from .dataset import TARGETS, DatasetBuilder
from .design import BONE_TARGETS
from .evaluation import (
    INDEPENDENT_TEST,
    PUBLISHED_TEST,
    SYNTHETIC_TEST,
    ModelEvaluator,
    published_predictions,
)
from .lock import only_one
from .models import LEARNED_MODELS, GibsonAshbyReference
from .optimiser import DesignOptimiser
from .plots import ChartWriter

DISCLAIMER = (
    "Design support only. Predictions are not clinically validated: physical "
    "testing and medical approval are required before any use in a patient."
)
BUSY = (
    "Another run is still in progress. Wait for it to finish, then run this "
    "command again."
)


class Pipeline:
    """Runs each step in order and writes the results to the outputs folder."""

    def __init__(self, project_dir: Path):
        """Set the data and output locations."""
        self.data_dir = Path(project_dir) / "data"
        self.output_dir = Path(project_dir) / "outputs"
        self.choice_file = self.output_dir / "selected_model.json"

    def run(self) -> dict:
        """Run every step and return the selected model with its details."""
        with only_one("run", BUSY):
            self.output_dir.mkdir(exist_ok=True)
            self._check_files_are_free()
            return self._run_steps()

    def _run_steps(self) -> dict:
        """Run the five steps in order."""

        print("[1/5] Building the dataset")
        evaluator = ModelEvaluator(self._build_dataset())

        print(
            "[2/5] Training the models and checking them against published "
            "experiments"
        )
        name, model, check, scores = self._train_and_compare(evaluator)

        print("[3/5] Analysing errors and feature importance")
        by_porosity = evaluator.error_by_porosity(model, check)
        importance = evaluator.feature_importance(model)
        self._write(check, self.output_dir / "published_check.csv")
        self._write(by_porosity, self.output_dir / "error_by_porosity.csv")
        self._write(importance, self.output_dir / "feature_importance.csv")

        print("[4/5] Searching for the best designs")
        searches = self._search_designs(model, evaluator.published)

        print("[5/5] Drawing the charts")
        self._draw_charts(
            name,
            model,
            evaluator,
            check,
            scores,
            by_porosity,
            importance,
            searches["trabecular"],
        )
        # Saved last, so an interrupted run is never taken for a complete one.
        details = self._save_choice(name, check)

        print(f"\nDone. Results are in: {self.output_dir}")
        print(DISCLAIMER)
        return {**details, "model": model, "published": evaluator.published}

    def _build_dataset(self) -> pd.DataFrame:
        """Step 1: combine published and synthetic data and save the table."""
        data = DatasetBuilder(self.data_dir).build()
        self._write(data, self.data_dir / "scaffold_dataset.csv")
        published = data[data.origin == "published"]
        print(
            f"      {len(published)} published measurements from "
            f"{published.source_id.nunique()} studies, "
            f"{len(data) - len(published)} synthetic samples"
        )
        return data

    def _train_and_compare(self, evaluator: ModelEvaluator):
        """Step 2: train and score every model, then pick the best."""
        models, checks, scores, validation = {}, {}, [], {}
        for model_class in [GibsonAshbyReference, *LEARNED_MODELS]:
            name = model_class.name
            models[name] = evaluator.fit(model_class)
            checks[name] = evaluator.published_check(model_class)
            scores += evaluator.score(models[name], checks[name])
            # The formula is only a reference, so it cannot be selected.
            if model_class is not GibsonAshbyReference:
                validation[name] = evaluator.validation_error(models[name])
            print(f"      {name}: done")

        order = [SYNTHETIC_TEST, PUBLISHED_TEST, INDEPENDENT_TEST]
        scores = pd.DataFrame(scores).sort_values(
            "tested_on", key=lambda c: c.map(order.index), kind="stable"
        )
        self._write(scores, self.output_dir / "model_scores.csv")
        print_scores(scores)
        best = min(validation, key=validation.get)
        print(f"      Selected model (lowest validation error): {best}")
        return best, models[best], checks[best], scores

    def _save_choice(self, name: str, check: pd.DataFrame) -> dict:
        """Record which model won and its typical error per material."""
        details = {
            "fingerprint": self._fingerprint(),
            "name": name,
            "typical_error_pct": {
                t: (check[f"predicted_{t}"] / check[t] - 1)
                .abs()
                .mul(100)
                .groupby(check.material)
                .median()
                .to_dict()
                for t in TARGETS
            },
        }
        self.choice_file.write_text(
            json.dumps(details, indent=2), encoding="utf-8"
        )
        return details

    def _search_designs(self, model, published) -> dict:
        """Step 4: find the best designs for each bone type and save them."""
        searches = {}
        for bone, target in BONE_TARGETS.items():
            best, grid = DesignOptimiser(
                model, target, published=published
            ).search()
            searches[bone] = (best, grid)
            self._write(best, self.output_dir / f"best_designs_{bone}.csv")
            print(f"\n      Best designs for {bone} bone:")
            print_designs(best)
        return searches

    def _draw_charts(
        self,
        name,
        model,
        evaluator,
        check,
        scores,
        by_porosity,
        importance,
        search,
    ) -> None:
        """Step 5: save the six charts."""
        charts = ChartWriter(self.output_dir / "charts")
        charts.parity(
            "1_synthetic_test.png",
            f"Held-out synthetic designs: {name}",
            f"{len(evaluator.test)} designs the model never saw in training.",
            evaluator.test,
            model.predict(evaluator.test),
        )
        charts.parity(
            "2_published_check.png",
            f"Published experiments: {name}",
            f"{len(check)} measurements from {check.source_id.nunique()} "
            "studies. Each study was predicted by a model trained without it.",
            check,
            published_predictions(check),
        )
        charts.model_comparison(scores)
        charts.error_by_porosity(by_porosity, name)
        charts.feature_importance(importance, name)
        best, grid = search
        charts.design_search(grid, best, BONE_TARGETS["trabecular"])

    def load_or_run(self) -> dict:
        """Refit the selected model, or run every step if it is out of date.

        Only plain text is saved, never the trained model. Python loads saved
        models with pickle, which can run hidden code from a tampered file.
        """
        try:
            details = json.loads(self.choice_file.read_text(encoding="utf-8"))
            current = details["fingerprint"] == self._fingerprint()
        except (OSError, ValueError, KeyError, TypeError):
            current = False
        if not current:
            print(
                "No up-to-date results found, so running the full project "
                "first.\n"
            )
            return self.run()
        classes = {c.name: c for c in LEARNED_MODELS}
        evaluator = ModelEvaluator(DatasetBuilder(self.data_dir).build())
        model = evaluator.fit(classes[details["name"]])
        return {**details, "model": model, "published": evaluator.published}

    def _check_files_are_free(self) -> None:
        """Fail at the start if a result is open in Excel, not at the end."""
        for file in [
            self.data_dir / "scaffold_dataset.csv",
            *self.output_dir.rglob("*.*"),
        ]:
            if file.is_file():
                open(file, "ab").close()

    def _fingerprint(self) -> str:
        """Return an ID that changes with the code or the source data."""
        digest = hashlib.sha256()
        files = sorted(Path(__file__).parent.rglob("*.py"))
        files += [
            self.data_dir / "published_measurements.csv",
            self.data_dir / "sources.csv",
        ]
        for file in files:
            digest.update(file.read_bytes())
        return digest.hexdigest()

    @staticmethod
    def _write(table: pd.DataFrame, path: Path) -> None:
        """Save a table as CSV with six significant digits.

        The file is swapped in when complete, so a crash cannot leave half a
        table behind.
        """
        temporary = path.with_suffix(".tmp")
        table.to_csv(temporary, index=False, float_format="%.6g")
        temporary.replace(path)


def print_scores(scores: pd.DataFrame) -> None:
    """Print R2, RMSE and MAE for every model."""
    for test, rows in scores.groupby("tested_on", sort=False):
        print(f"\n      Tested on {test}:")
        print(
            f"      {'Model':<24}{'Target':<12}{'R2':>7}{'RMSE':>9}{'MAE':>9}"
            f"{'Median error':>14}"
        )
        for r in rows.itertuples():
            target, unit = (
                ("stiffness", "GPa")
                if r.target == TARGETS[0]
                else ("strength", "MPa")
            )
            print(
                f"      {r.model:<24}{target:<12}{r.r2:>7.3f}{r.rmse:>9.3g}"
                f"{r.mae:>9.3g}"
                f"{r.median_error_pct:>13.0f}%  ({unit})"
            )
    print()


def print_designs(best: pd.DataFrame) -> None:
    """Print the best designs as a table."""
    if best.empty:
        print(
            "      No design meets these limits. Try a lower minimum strength "
            "or wider ranges.\n"
        )
        return
    print(
        f"      {'#':<3}{'Material':<10}{'Unit cell':<11}{'Porosity':>9}"
        f"{'Pore um':>9}"
        f"{'Strut um':>9}{'E GPa':>8}{'S MPa':>8}  Tested nearby"
    )
    for d in best.itertuples():
        print(
            f"      {d.rank:<3}{d.material:<10}{d.unit_cell:<11}"
            f"{d.porosity:>9.1%}"
            f"{d.pore_size_um:>9.0f}{d.strut_thickness_um:>9.0f}"
            f"{d.elastic_modulus_gpa:>8.3g}"
            f"{d.compressive_strength_mpa:>8.3g}  {d.tested_nearby}"
        )
    print()
