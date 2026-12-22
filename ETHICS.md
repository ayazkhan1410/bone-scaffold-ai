# Ethical analysis

This tool predicts how stiff and strong a bone scaffold will be. If a wrong prediction were trusted, a scaffold could fail inside a patient. The figures below come from the selected model, the random forest.

## Bias and mitigation

**Risk.** The data are narrow, so the model is less reliable outside them.

- There are three materials, four unit cells and 37 published measurements from five studies. Of these, 22 come from one PLA study.
- The other 2,000 rows come from the Gibson-Ashby formula, so the model inherits its simplifications.
- Real bone differs with age, sex and health. The target ranges (0.2-2 GPa for trabecular bone, 4-30 GPa for cortical bone) are general and do not describe any one patient.

**What we did.**

- Every published study was predicted by a model trained without it.
- Error is reported across the design range in `outputs/error_by_porosity.csv`. The median stiffness error on published measurements runs from 10% (50-60% porosity) to 24% (80-90%, where there is only one measurement).
- Error is also reported by material. The median strength error is 41% for PLA, 92% for PCL-HA and 143% for Ti6Al4V.
- An inconsistent published measurement was left out of training but kept in the check, so it does not make the results look better.
- The tool does not claim to be valid for all patients.

## Transparency and explainability

- Material carries 75% of the feature importance for stiffness and 76% for strength. Porosity carries 22% for both. This agrees with mechanics: the solid material sets the scale, and porosity reduces it.
- Pore size and strut thickness have little importance of their own (2% or less), because they act through porosity.
- Material scores highly partly because the three materials differ so much. Titanium is about 50 times stiffer than PLA.
- The simple formula is scored beside the models. The models do not clearly beat it, and the report says so.
- Every published value is listed with its study, DOI and table.

## Data privacy

The project uses no patient data. All measurements come from published laboratory tests on printed samples, and the tool sends no data anywhere. If patient scans were used later to personalise scaffolds, they would need informed consent, anonymisation and secure storage.

## Accountability and fairness

- The tool only supports design. It prints this warning with every result: "Predictions are not clinically validated: physical testing and medical approval are required before any use in a patient."
- Responsibility stays with the engineers and clinicians who choose, test and approve a scaffold.
- Each prediction is shown with its typical error for that material.
- Each suggested design says whether a similar scaffold has been tested. The top trabecular design has not been.
- The search asks for 3 times the required strength, because titanium strength was predicted up to 3 times too high.
- Fairness: the bone ranges are general, so a design that suits an average adult may not suit a child or a person with osteoporosis. Patient-specific targets would be needed.

## Societal impact

**Benefits.** Screening designs on a computer can reduce the number of scaffolds that must be printed and tested. That could make implants faster and cheaper to develop, and widen access to treatment. The tool is free to run on an ordinary computer.

**Risks.** A precise-looking number can be over-trusted. The model reaches R2 0.985 for stiffness on synthetic designs, but its median strength error on independent experiments is 110%. Quoting only the first figure would be misleading, so both are reported together.

## Link to the Sustainable Development Goals

The project supports SDG 9 (Industry, Innovation and Infrastructure) by helping to reduce the time and cost of designing 3D-printed implants.
