# Machine-Learning-Based Framework for SLM and LIBD Classification (LiSeM-Pro)

## 1. Project Overview

LiSeM-Pro is a research-oriented application implementing the machine learning component of the framework developed in the study *“Fragility-informed continuous severity representation of surface liquefaction manifestations: LPI threshold recalibration and extension to building damage.”*

Developed at the Universidade do Minho, the application supports the classification of surface liquefaction manifestations (SLM) and liquefaction-induced building damage (LIBD) using supervised machine learning models trained on harmonised post-earthquake observations from New Zealand, Italy and Chile.

The application provides an accessible interface for applying pretrained CatBoost models to user-supplied datasets. Its purpose is to support exploratory liquefaction-vulnerability assessment, facilitate batch inference and provide access to the classification models developed in the research.

The models are intended for research and preliminary screening applications. Their predictions should not be interpreted as site-specific engineering damage assessments or independently validated estimates of future building performance.

## 2. Features and Models

### Model 3: Surface Liquefaction Manifestation (SLM) Classification

**Target:** Three-class SLM severity classification.

**Output classes:**

- `0`: None or Minor manifestation (N/Mi).
- `1`: Moderate manifestation (Mo).
- `2`: Severe manifestation (S).

**Input predictors:** Earthquake magnitude (M), peak ground acceleration (PGA), groundwater-table (GWT) depth and liquefaction potential index (LPI).

**Development dataset:** 14,903 harmonised observations from New Zealand, Italy and Chile.

**Evaluation:** Model performance was assessed using a site-grouped 80/20 training–hold-out partition, with hyperparameter optimisation performed exclusively within the training data using grouped cross-validation.

The hold-out dataset comprised 3,008 observations from 1,153 sites.

**Reported hold-out performance:**

- Overall accuracy: 0.796 (95% CI: 0.784–0.807).
- Balanced accuracy: 0.686.
- Macro-F1: 0.581.
- Severe-class recall: 0.581.
- Severe-class precision: 0.260.

These results represent internal evaluation on held-out sites. They do not establish independent geographical transferability to earthquakes or geological settings outside the development data.

### Model 4: Liquefaction-Induced Building Damage (LIBD) Classification

**Target:** Binary classification of building-damage occurrence.

**Output classes:**

- `0`: No damage.
- `1`: Damage.

**Input predictors:** Earthquake magnitude (M), PGA, GWT depth, LPI and field-observed SLM severity class.

**Development dataset:** 123 observations from Italy and Chile, comprising 55 No-damage and 68 Damage cases.

**Evaluation:** Five-fold nested cross-validation with repeated inner validation for hyperparameter optimisation. The outer validation strategy grouped Italian observations sharing the same municipality/locality-level damage-label source, while Chilean observations were treated as individual sites.

**Reported nested cross-validation performance:**

- Mean overall accuracy: 0.919 (SD = 0.059).
- Mean Macro-F1: 0.915 (SD = 0.063).
- Mean weighted F1: 0.916 (SD = 0.061).

These results are conditional on the availability of field-observed SLM severity and should be interpreted in the context of the limited dataset and the differences in the spatial resolution of damage labels.

### Prospective Application

Model 4 was developed and evaluated using field-observed SLM severity. Where observed manifestations are unavailable, the SLM class predicted by Model 3 may be supplied as an alternative input for exploratory prospective applications.

This constitutes a sequential Model 3–Model 4 implementation. **The reported validation performance of Model 4 does not establish the performance of this sequential configuration**, which has not been independently evaluated.

Model 4 expects an SLM severity-class input. A complete probability vector from Model 3 should not be supplied directly unless an appropriate probabilistic interface is developed and validated.

## 3. Data Provenance and Model Limitations

### Geotechnical Data

The development datasets combine observations from regions with different data-collection procedures and geotechnical information.

For New Zealand, LPI values were calculated from available CPT profiles using the Boulanger and Idriss (2016) liquefaction-triggering procedure. The Italian dataset included reported LPI values.

For Chile, site-specific LPI values were unavailable and were estimated using the published global geospatial surrogate model developed by Sanger et al. (2025). The spatially varying parameters were extracted from the corresponding GeoTIFF maps, and LPI was calculated using the authors' formulation based on magnitude-scaled PGA.

Valid estimates were obtained for 78 of the original 87 Chilean observations. Nine sites were excluded because the required geospatial model parameters were unavailable.

These estimates were not derived from site-specific CPT profiles and introduce additional model-based uncertainty. Field-observed SLM severity was not used as an input to the Chilean LPI estimation procedure.

### Model 3 Limitations

The development dataset is strongly imbalanced, with N/Mi observations substantially outnumbering Moderate and Severe manifestations. Although class-weighting strategies were incorporated during optimisation, the model retains limited precision for Severe manifestations.

Consequently, a Severe prediction should not be interpreted as confirmation that severe surface manifestations will occur at a given location.

### Model 4 Limitations

Model 4 was developed using a relatively small dataset containing observations with different levels of spatial detail. Italian damage indicators were derived from municipality/locality-level information, whereas Chilean observations provided site-level indicators.

This difference can affect the interpretation and transferability of the damage labels.

Furthermore, the model's evaluation was performed using field-observed SLM severity. Its performance should not be assumed to apply to predictions based on SLM classes estimated by another model.

### Regional Transferability

The models were trained using harmonised observations from different earthquakes and geographical regions. Their predictive performance outside the represented seismic, geological and geotechnical conditions has not been independently established.

Users should examine the compatibility of their input data with the development datasets before interpreting model outputs. Predictions under extrapolative conditions require particular caution and may necessitate additional validation or retraining.

## 4. File Structure and Application Usage

### Repository Structure

```text
LiSeM-Pro/
├── app.py
├── src/
│   └── predictor.py
├── models/
├── requirements.txt
├── install_dependencies.bat
└── README.md
```

The application is implemented using Streamlit, and model inference is performed through the `UniversalPredictor` class.

### Installation

Clone the repository:

```bash
git clone https://github.com/magnades/LiSeM-Pro.git
cd LiSeM-Pro
```

Install the required Python dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

### Web Application Workflow

1. **Model selection:** Select the desired classification model through the application sidebar (`geotechnical_classifier` or `structural_classifier`).
2. **Input template:** Download the Excel template corresponding to the selected model.
3. **Input preparation:** Populate the required predictor columns using the units, encodings and data formats specified by the template.
4. **Batch prediction:** Upload the completed Excel file and run the inference procedure.
5. **Results export:** Download the generated Excel file containing the input data, predicted classes, class labels and associated prediction probabilities.

The output includes `Model_Prediction_Code`, `Model_Prediction_Label` and the class-probability variables generated by the application.

**Web application:** https://lisem-pro.streamlit.app/

## 5. Reproducibility and Model Versioning

LiSeM-Pro provides access to pretrained classification models and supports reproducible inference when the model files, application code, dependencies and input data are fixed.

The ability to reproduce model training and the published evaluation metrics additionally requires access to the corresponding processed datasets, preprocessing procedures, training scripts, hyperparameter configurations, random seeds and validation partitions.

The numerical results described above correspond to the revised scientific methodology dated December 2026. Users should verify that the model files deployed through the application correspond to this methodology before comparing their outputs with the reported metrics.

## 6. Credits and Attribution

**Machine learning implementation, scripting and application development:** Juan Carlos Pantoja.

**Scientific methodology:** Alejandro Cruz Escobar, Doctoral Researcher, Civil Engineering, Universidade do Minho.

**Technical review:** Dr. Shaghayegh Karimzadeh.

**Research supervision:** Prof. Paulo B. Lourenço, Dr. Shaghayegh Karimzadeh and Dr. Nicola Chieffo.

**Institution:** Universidade do Minho, Portugal.

## 7. Scientific Disclaimer

LiSeM-Pro is a research-oriented application intended for academic investigation, exploratory classification and preliminary liquefaction-vulnerability screening.

Its predictions are subject to limitations related to training-data representativeness, class imbalance, geotechnical uncertainty, damage-label resolution and regional transferability.

The application is not a substitute for site-specific geotechnical investigations, structural inspections, liquefaction-triggering analyses, detailed engineering assessments or professional engineering judgement.

The models and application are provided without guarantees of accuracy or suitability for any particular engineering purpose. Users remain responsible for evaluating the appropriateness of their inputs, interpreting the results and complying with applicable professional and regulatory requirements.

## 8. License

The project currently declares a Creative Commons Attribution-NonCommercial 3.0 Unported licence.

The copyright holders should confirm the applicable licensing terms for the software source code, documentation and model files and provide the corresponding licence text in the repository. Any permissions for reuse or redistribution must be consistent with those terms.