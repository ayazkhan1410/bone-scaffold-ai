# AI-Driven Design of Bioinspired Bone Scaffolds

This tool predicts the stiffness and compressive strength of a 3D-printed bone scaffold from its design, then searches for porous designs that match the stiffness of natural bone.

> Design support only. Predictions are not clinically validated. Physical testing and medical approval are required before any use in a patient.

## Run it

New to Python? Follow `Getting Started.pdf`, which explains every step.

You need 64-bit Python 3.10 or newer from [python.org](https://www.python.org). Python 3.14 is recommended, because the tool was tested with it on Windows 11. Open a terminal in this folder and run:

```
python main.py
```

That one command does everything. The first run needs internet, because it downloads about 250 MB of libraries. Later runs work offline and take about half a minute.

The libraries go into a private environment, `.bone_scaffold_env` in your user folder, so your other Python projects are not affected. To uninstall, delete that folder, this one, and the two small `.bone_scaffold_*.lock` files in your user folder.

Run one copy at a time, and close any results file you have open in Excel before running again. The tool tells you if either gets in the way.

## What you get

| File in `outputs/` | Contents |
|---|---|
| `best_designs_trabecular.csv`, `best_designs_cortical.csv` | the most porous designs that match each bone type |
| `model_scores.csv` | R2, RMSE and MAE for every model |
| `published_check.csv` | predictions beside the published experimental values |
| `error_by_porosity.csv` | error across the design range |
| `feature_importance.csv` | which inputs matter most |
| `selected_model.json` | which model was chosen and its typical errors |
| `charts/` | six charts of the results above |

The full dataset is written to `data/scaffold_dataset.csv` and described in `data/DATASET.md`.

## Try your own designs

Predict one design (sizes in micrometres):

```
python main.py predict --material Ti6Al4V --unit-cell gyroid --pore-size 600 --strut 200
```

Search for designs that match a bone type, or your own stiffness range in GPa:

```
python main.py optimise --bone cortical --min-strength 25
python main.py optimise --modulus 0.5 1.5 --material PLA
```

Materials: Ti6Al4V, PLA, PCL-HA. Unit cells: cubic, gyroid, diamond, primitive. Add `--help` to any command for all options.

## Results

The random forest was selected because it had the lowest validation error.

| Median error of the random forest | Stiffness | Strength |
|---|---|---|
| 291 held-out synthetic designs | 8% (R2 0.985) | 9% (R2 0.950) |
| 37 published measurements | 14% (R2 -0.805) | 49% (R2 0.626) |
| 15 of those, from studies not used to set the formula | 27% (R2 -2.372) | 110% (R2 0.528) |

- **Trust stiffness more than strength.** Titanium strength was predicted up to 3 times too high, and PCL-HA strength at least 10 times too low.
- **One measurement causes the negative stiffness R2.** Dhiman 2021 reports a value far below similar scaffolds. Without it, R2 is 0.76 for all published measurements. `data/DATASET.md` explains why it is kept in the check.
- **The models do not clearly beat the Gibson-Ashby formula.** This is expected, because the formula generated most of the training data.

Because of these errors, the design search keeps a margin: stiffness must clear both ends of the bone range by about 15%, and predicted strength must be 3 times the minimum.

| Bone type | Most porous design found | Porosity | Predicted stiffness | Predicted strength |
|---|---|---|---|---|
| Trabecular | Ti6Al4V cubic, 795 um pores, 200 um struts | 89.5% | 1.22 GPa | 9.4 MPa |
| Cortical | Ti6Al4V cubic, 475 um pores, 300 um struts | 66.6% | 12.0 GPa | 60.2 MPa |

The trabecular design is far from any published measurement (`tested_nearby` is `no`), so test it before relying on it. The most porous trabecular design with a similar published measurement is the PLA gyroid at 62.5%.

## How the code is organised

| File | Role |
|---|---|
| `main.py` | single entry point; sets up the libraries on the first run |
| `scaffold/design.py` | `ScaffoldDesign`, materials, unit cells, geometry and the Gibson-Ashby formula |
| `scaffold/dataset.py` | `DatasetBuilder` |
| `scaffold/models/base.py` | `BaseModel`, the shared interface for training, predicting and evaluating |
| `scaffold/models/regression.py` | linear, polynomial and random forest models |
| `scaffold/models/neural_net.py` | the neural network (PyTorch) |
| `scaffold/evaluation.py` | `ModelEvaluator`: held-out tests, published check, feature importance |
| `scaffold/optimiser.py` | `DesignOptimiser` |
| `scaffold/plots.py` | charts |
| `scaffold/pipeline.py`, `scaffold/cli.py` | run the steps in order; read the commands |
| `scaffold/lock.py`, `scaffold/metrics.py` | allow one run at a time; calculate the scores |

The ethical analysis is in `ETHICS.md`. The final report is supplied separately and is not part of the public repository.
