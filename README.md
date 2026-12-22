# AI-Driven Design of Bioinspired Bone Scaffolds

This Python tool predicts how stiff and strong a 3D-printed bone scaffold will be. It then finds the most porous designs that match natural bone.

![How the tool turns a scaffold design into a prediction](docs/images/overview.png)

> **Design support only.** Predictions are not clinically validated. Physical testing and medical approval are required before any use in a patient.

## Run it

Install 64-bit [Python](https://www.python.org) 3.10 or newer (tested with 3.14 on Windows 11). Then open a terminal in this folder and run:

```
python main.py
```

The first run downloads about 250 MB of libraries: NumPy, pandas, scikit-learn, Matplotlib and PyTorch. Later runs work offline and take about half a minute. Results are saved in `outputs/`.

New to Python? Follow [Getting Started.pdf](Getting%20Started.pdf).

## What it looks like

The tool runs in a terminal and has no graphical interface. These images show its real output.

**Predict one design** (sizes in micrometres):

![Terminal output of the predict command](docs/images/terminal_predict.png)

**Find the best designs for a type of bone:**

![Terminal output of the optimise command](docs/images/terminal_optimise.png)

**Every design checked for trabecular (spongy) bone.** Stars mark the best ones:

![Chart of predicted stiffness against porosity](outputs/charts/6_design_search.png)

Materials: Ti6Al4V, PLA, PCL-HA. Unit cells: cubic, gyroid, diamond, primitive. Add `--help` to any command for all options.

## How accurate is it?

Four models are compared: linear regression, polynomial regression, random forest and a neural network. The random forest had the lowest validation error, so the tool uses it.

| Median error of the random forest | Stiffness | Strength |
|---|---|---|
| 291 synthetic designs not used in training | 8% | 9% |
| 37 published lab measurements | 14% | 49% |
| 15 of those, from studies not used to set the formula | 27% | 110% |

- **Stiffness is useful for screening. Strength is a rough estimate.** The search therefore asks for 3 times the required strength.
- **The models do not clearly beat the Gibson-Ashby formula**, which generated most of the training data.
- **The top titanium design has no similar published test**, so test it before relying on it.

![Predictions compared with published measurements](outputs/charts/2_published_check.png)

R2, RMSE and MAE for every model are in [model_scores.csv](outputs/model_scores.csv).

## Project files

| Path | Contents |
|---|---|
| `main.py` | the single entry point; installs the libraries on the first run |
| `scaffold/` | the code: designs, dataset, models, evaluation, optimiser and charts |
| `data/` | published measurements with sources, and the [dataset description](data/DATASET.md) |
| `outputs/` | scores, best designs and charts |
| `ETHICS.md` | the [ethical analysis](ETHICS.md) |

To uninstall, delete this folder, then `.bone_scaffold_env` and the `.bone_scaffold_*.lock` files in your user folder.
