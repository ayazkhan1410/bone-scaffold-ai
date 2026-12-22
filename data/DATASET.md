# Dataset description

`scaffold_dataset.csv` is rebuilt on every run from two sources. The `origin` column says which source a row came from, and the `source` column gives the study and DOI.

No standard public dataset covers these design parameters, so this one was assembled for the project.

## Columns

| Column | Meaning |
|---|---|
| `origin` | `published` or `synthetic` |
| `split` | `published`, or `train` / `validation` / `test` for synthetic rows |
| `source_id` | key into `sources.csv` |
| `material`, `unit_cell` | Ti6Al4V, PLA or PCL-HA; cubic, gyroid, diamond or primitive |
| `porosity` | fraction from 0 to 1 |
| `pore_size_um`, `strut_thickness_um` | micrometres; strut means wall thickness for gyroid, diamond and primitive |
| `elastic_modulus_gpa` | compressive elastic modulus |
| `compressive_strength_mpa` | compressive strength |
| `strength_type` | `yield`, `peak` or `ultimate`, as each paper reports it; `model` for synthetic rows |
| `use_in_training` | `no` for a measurement that is only used for checking |

## (a) Published measurements: 37 rows from 5 studies

`published_measurements.csv` holds the values and `sources.csv` gives the full citation and the exact table for each study. All five papers are open access.

| Study | Material | Unit cells | Rows |
|---|---|---|---|
| Zaharin 2018 | Ti6Al4V | cubic, gyroid | 8 |
| Piffaut 2026 | PLA | gyroid, diamond, primitive | 22 |
| Naghavi 2022 | Ti6Al4V | gyroid, diamond | 2 |
| Dhiman 2021 | Ti6Al4V | cubic | 1 |
| Yazdanpanah 2023 | PCL with 30% nano-hydroxyapatite | cubic (stacked strands) | 4 |

Points to know when using these rows:

- Pore size and porosity are measured values where the paper gives them, otherwise design values. Strut thickness is always the design value, except in Yazdanpanah 2023, where it was measured.
- Yazdanpanah 2023 reports a porosity of "about 50%", so all four rows use 0.50. Pore size there is calculated as strand spacing minus strand diameter.
- The studies define strength differently (yield, peak or ultimate).
- Dhiman 2021 reports a stiffness of 1.1 GPa for a cubic titanium scaffold with 45% porosity. Zaharin 2018 measured 14.6 GPa for the same material and cell at 57% porosity. A denser scaffold should be stiffer, not 13 times softer, so this value is not used for training. It still counts in every published check, because leaving it out would flatter the models.
- Piffaut 2026 also supplies the stiffness constants in the table below, so its rows are not an independent test of stiffness. The scores therefore include a separate "independent experiments" test without that study.

## (b) Synthetic samples: 2,000 rows

1. Material and unit cell are picked at random, with pore size from 200-1500 um and strut thickness from 150-800 um.
2. Porosity is calculated from the cell geometry, because pore size and strut thickness already fix it. A random deviation (standard deviation 1.5 points) represents printing error. Designs outside 40-90% porosity are dropped.
3. The Gibson-Ashby model gives the properties, with relative density = 1 - porosity:
   - modulus = C x solid modulus x (relative density)^n
   - strength = 0.3 x solid strength x (relative density)^1.5
4. Random log-normal noise is added: about 10% on modulus and 12% on strength. These noise levels are assumptions.

| Unit cell | C | n | Geometry | Source |
|---|---|---|---|---|
| Cubic | 1.0 | 2.0 | 1 - porosity = 3x^2 - 2x^3, where x = strut / (pore + strut) | textbook constants; geometry agrees with Ahmadi 2015 within 1 point |
| Gyroid | 0.651 | 1.74 | m1 = 3.09, m2 = 0.50 | Piffaut 2026 |
| Diamond | 0.918 | 1.91 | m1 = 3.84, m2 = 0.50 | Piffaut 2026 |
| Primitive | 0.609 | 2.04 | m1 = 2.35, m2 = 0.94 | Piffaut 2026 |

For the last three, 1 - porosity = m1 x wall / cell size, and pore size = m2 x cell size - wall.

| Solid material | Modulus (GPa) | Strength (MPa) | Source |
|---|---|---|---|
| Ti6Al4V | 109 | 960 | Zaharin 2018 |
| PLA | 2.175 | 60 | modulus from Piffaut 2026; strength is an assumed typical value |
| PCL-HA | 0.341 | 9.13 | Rezania 2022, 20% HA filament tested in tension |

The PCL-HA strength is the weakest input. It comes from a tension test on a different mix, and the formula then gives strengths 10 to 14 times lower than Yazdanpanah 2023 measured. Treat PCL-HA strength predictions as unreliable.

## Repeatability

The random seed is fixed (42), so every run produces the same dataset.
