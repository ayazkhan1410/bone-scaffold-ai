"""Command-line interface."""

import argparse
import sys
import traceback
from pathlib import Path

import pandas as pd

from .dataset import TARGETS
from .design import (
    BONE_TARGETS,
    MATERIALS,
    UNIT_CELLS,
    BoneTarget,
    InputError,
    ScaffoldDesign,
    check_range,
)
from .optimiser import DesignOptimiser
from .pipeline import DISCLAIMER, Pipeline, print_designs

PROJECT_DIR = Path(__file__).resolve().parent.parent


def build_parser() -> argparse.ArgumentParser:
    """Describe the commands and their options."""
    parser = argparse.ArgumentParser(
        prog="python main.py",
        description="Predict and design bioinspired bone scaffolds. "
        "With no command, the whole project runs.",
    )
    commands = parser.add_subparsers(dest="command")

    predict = commands.add_parser(
        "predict", help="predict the properties of one design"
    )
    predict.add_argument(
        "--material", required=True, help=", ".join(MATERIALS)
    )
    predict.add_argument(
        "--unit-cell", required=True, help=", ".join(UNIT_CELLS)
    )
    predict.add_argument(
        "--pore-size", type=float, required=True, help="micrometres"
    )
    predict.add_argument(
        "--strut", type=float, required=True, help="thickness, micrometres"
    )
    predict.add_argument(
        "--porosity",
        type=float,
        help="fraction such as 0.7; worked out from the geometry if left out",
    )

    optimise = commands.add_parser(
        "optimise", help="search for designs that match bone"
    )
    optimise.add_argument(
        "--bone", default="trabecular", choices=list(BONE_TARGETS)
    )
    optimise.add_argument(
        "--modulus",
        type=float,
        nargs=2,
        metavar=("MIN", "MAX"),
        help="your own stiffness range in GPa, instead of the bone's",
    )
    optimise.add_argument("--min-strength", type=float, help="MPa")
    optimise.add_argument(
        "--pore-size",
        type=float,
        nargs=2,
        metavar=("MIN", "MAX"),
        default=(300.0, 900.0),
        help="micrometres",
    )
    optimise.add_argument(
        "--material", action="append", help="repeat to allow several"
    )
    return parser


def predict_one(args) -> None:
    """Predict one design and say which bone types it matches."""
    design = ScaffoldDesign(
        args.material,
        args.unit_cell,
        args.pore_size,
        args.strut,
        args.porosity,
    )
    bundle = Pipeline(PROJECT_DIR).load_or_run()
    predicted = (
        bundle["model"].predict(pd.DataFrame([design.as_record()])).iloc[0]
    )

    print(
        f"{design.material} {design.unit_cell}, porosity "
        f"{design.porosity:.1%}, pores {design.pore_size_um:g} um, struts "
        f"{design.strut_thickness_um:g} um"
    )
    print(f"Model: {bundle['name']}")
    for target, label, unit in (
        (TARGETS[0], "Elastic modulus", "GPa"),
        (TARGETS[1], "Compressive strength", "MPa"),
    ):
        error = bundle["typical_error_pct"][target][design.material]
        print(
            f"  {label:<21}{predicted[target]:>8.3g} {unit}   "
            f"(typical error against published {design.material} tests: "
            f"{error:.0f}%)"
        )
    for bone in BONE_TARGETS.values():
        low, high = bone.modulus_gpa
        inside = (
            "matches"
            if low <= predicted[TARGETS[0]] <= high
            else "does not match"
        )
        print(f"  Stiffness {inside} {bone.name} bone ({low:g}-{high:g} GPa)")
    if abs(design.porosity - design.geometric_porosity) > 0.10:
        print(
            "  Warning: this pore size and strut thickness normally give a "
            f"porosity of about {design.geometric_porosity:.0%}, so check "
            "your inputs."
        )
    print(DISCLAIMER)


def optimise(args) -> None:
    """Search for the best designs with the settings the user gave."""
    target = BONE_TARGETS[args.bone]
    if args.modulus:
        low, high = (
            check_range("Modulus", v, (0.001, 200), " GPa")
            for v in args.modulus
        )
        if low >= high:
            raise InputError("The minimum modulus must be below the maximum.")
        target = BoneTarget("custom", (low, high), target.strength_mpa)
    settings = {
        "pore_range": args.pore_size,
        "min_strength_mpa": args.min_strength,
        "materials": args.material,
    }
    # Check the settings before any long training.
    DesignOptimiser(None, target, **settings)
    bundle = Pipeline(PROJECT_DIR).load_or_run()
    optimiser = DesignOptimiser(
        bundle["model"], target, published=bundle["published"], **settings
    )
    best, _ = optimiser.search()
    low, high = target.modulus_gpa
    print(
        f"Most porous designs with a stiffness of {low:g}-{high:g} GPa and a "
        f"strength of at least {optimiser.min_strength:g} MPa\n"
        f"(predicted strength must be {optimiser.STRENGTH_SAFETY_FACTOR:g} "
        "times that, because predictions can be too high):"
    )
    print_designs(best)
    print(DISCLAIMER)


def run(arguments: list[str]) -> int:
    """Run the chosen command and turn errors into clear messages."""
    # Replace characters the console cannot show instead of crashing.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    args = build_parser().parse_args(arguments)
    commands = {"predict": predict_one, "optimise": optimise}
    try:
        if args.command:
            commands[args.command](args)
        else:
            Pipeline(PROJECT_DIR).run()
        return 0
    except KeyboardInterrupt:
        message, code = "Stopped.", 130
    except InputError as error:
        message, code = f"Error: {error}", 2
    except PermissionError as error:
        message, code = (
            f"Error: cannot write {error.filename}. Close it if it is open "
            "in Excel or another program, then run again."
        ), 2
    except FileNotFoundError as error:
        message, code = f"Error: file not found: {error.filename}", 2
    except OSError as error:
        message, code = f"Error: {error}", 2
    except Exception:
        # A bug, not a user mistake: keep the details for whoever fixes it.
        log = PROJECT_DIR / "error.log"
        log.write_text(traceback.format_exc(), encoding="utf-8")
        message, code = f"Unexpected error. Details are in {log}", 1
    print(message, file=sys.stderr)
    return code
