# F1 Tyre Degradation Prediction

A Formula 1 data science and machine learning project exploring tyre stint performance and lap-time changes using 2024 race data. The project combines FastF1 data collection, data cleaning, calibration-based feature engineering, model evaluation, and an interactive Streamlit dashboard.

**Live Dashboard:** https://f1-tyre-degradation-prediction.streamlit.app/

## Project Overview

The project investigates how lap times change during tyre stints and whether machine learning models can estimate lap-time deviations from a stint-specific baseline.

**Races analysed:**
- Bahrain Grand Prix
- Saudi Arabian Grand Prix
- Australian Grand Prix
- Japanese Grand Prix
- Miami Grand Prix

**Key dataset figures:**
- 1,491 calibration records
- 2,810 prediction records
- 213 usable stints evaluated during dataset validation
- 74 event-exposed prediction laps retained

## Technology Stack

- Python 3.12
- FastF1
- Pandas and NumPy
- Matplotlib and Seaborn
- Plotly
- Scikit-learn
- Streamlit

## Methodology

### 1. Data Collection and Preparation

- Retrieved Formula 1 lap, stint, and race-control data using FastF1.
- Combined data across five 2024 race weekends.
- Cleaned and prepared the data for analysis and modelling.
- Investigated race-control events and their timing relative to lap telemetry.

### 2. Calibration-Based Dataset

A stint-specific baseline is calculated using the median lap time of the first seven eligible, clean, event-free calibration laps.

The prediction target is:

`lap_time_delta = lap_duration - baseline_lap_time`

This represents a lap-time deviation relative to the stint baseline. It is not a direct measurement of physical tyre wear.

### 3. Event Handling

- Calibration laps are restricted to event-free laps.
- Event-exposed prediction laps are retained.
- Race-control event exposure is analysed separately.
- Event associations are observational and should not be interpreted as causal effects.

### 4. Model Evaluation

Three models are compared:

- Dummy Regressor baseline
- Ridge Regression
- Random Forest Regressor

A Leave-One-Race-Out (LORO) evaluation strategy is used. Each race is held out in turn, with the remaining four races used for training.

## Model Performance

**Pooled Leave-One-Race-Out results**

| Model | MAE (seconds) | RMSE (seconds) | R² |
|---|---:|---:|---:|
| Dummy | 1.223 | 3.728 | -0.017 |
| Ridge | 1.351 | 3.730 | -0.017 |
| Random Forest | 1.457 | 4.066 | -0.209 |

The Dummy baseline achieved the lowest pooled MAE. None of the three models achieved positive R² on any of the five held-out races.

These results indicate that the tested machine learning models did not demonstrate reliable generalisation across unseen races. The results are reported as an experimental baseline rather than a successful high-accuracy prediction system.

## Dataset Validation

The final dataset validation completed nine checks, all passing:

- Calibration and prediction datasets are non-empty.
- Each usable stint has exactly seven calibration laps.
- Calibration laps are event-free.
- The target equals lap duration minus baseline.
- Event-exposed prediction laps are retained.
- Required prediction fields contain no missing values.
- Approved features exclude forbidden predictors.
- No duplicate driver-stint-lap prediction records exist.

## Interactive Dashboard

The Streamlit dashboard contains six sections:

1. **Overview** – project and dataset summary.
2. **Tyre Analysis** – tyre and stint performance exploration.
3. **Model Evaluation** – model performance comparisons.
4. **Event Impact** – analysis of race-control event exposure.
5. **Data Quality** – dataset validation and quality checks.
6. **Downloads** – downloadable filtered datasets and model evaluation results.

## Project Structure

```text
F1-Tyre-Degradation-Prediction/
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── fastf1_cache/
│
├── models/
│
├── reports/
│   └── figures/
│
├── src/
│   ├── data collection scripts
│   ├── data cleaning scripts
│   ├── feature engineering scripts
│   ├── model training and evaluation scripts
│   └── analysis and validation scripts
│
├── .gitignore
├── README.md
└── requirements.txt
```

Raw data, processed datasets, cached data, and saved model files are kept locally and excluded from version control.

## Installation

Clone the repository:

```powershell
git clone https://github.com/Im-Kamall/F1-Tyre-Degradation-Prediction.git
cd F1-Tyre-Degradation-Prediction
```

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the Dashboard

```powershell
python -m streamlit run dashboard\app.py
```

## Limitations and Future Improvements

- The target is a calibration-relative lap-time proxy, not a physical tyre-wear measurement.
- Lap times are influenced by factors beyond tyre degradation, including traffic, driver behaviour, track conditions, and race events.
- Negative pooled R² values indicate limited predictive performance on held-out races.
- More race weekends and stronger contextual features are needed to improve generalisation.
- Future work could investigate more robust tyre degradation targets, track-condition normalisation, and improved cross-race validation.

## Author

**Kamal Solanki**

- GitHub: [Im-Kamall](https://github.com/Im-Kamall)
- LinkedIn: [Kamal Solanki](https://www.linkedin.com/in/kamalsolanki-dev)

