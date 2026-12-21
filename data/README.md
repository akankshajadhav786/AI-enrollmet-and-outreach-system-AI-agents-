# Data Directory & Data Dictionary

This folder stores the full lineage of datasets across 15 major Indian states—from raw source files to the scaled feature matrix and final K-Means cluster assignments used by the agents.

---

## Directory Layout

| Path | Description |
|---|---|
| `raw dataset/` | Original unmodified source files (`GSDP_old.csv`, `Unemployment rate.csv`, `State wise distribution of population.xlsx`). |
| `Cleaned datasets/` | Standardized, state-aligned CSVs prepared for joining (`clean_census.csv`, `clean_gsdp.csv`, `clean_unemployment.csv`, `youth_population_15_29_by_state.csv`, `pmkvy_latest_year_2023_24.csv`). |
| `processed datasets/` | Earlier v1 artifacts from initial dataset engineering (`master_dataset.csv`, `ml_dataset.csv`, `scaled_dataset.csv`, `clustered_states_final.csv`). |
| `processed datasets/current data/` | **Active v2 artifacts** incorporating youth 15–29 demographics and PMKVY 2023–24 skilling rates (`master_dataset_final_clean.csv`, `ml_dataset_v2.csv`, `scaled_dataset_v2.csv`, `clustered_states_final_new.csv`). |

---

## Active States Covered (n = 15)

Andhra Pradesh · Assam · Bihar · Gujarat · Jharkhand · Karnataka · Kerala · Madhya Pradesh · Maharashtra · Odisha · Rajasthan · Tamil Nadu · Telangana · Uttar Pradesh · West Bengal

---

## Clustering Features (`ml_dataset_v2.csv` / `scaled_dataset_v2.csv`)

All 7 features below are standardized with `StandardScaler` prior to K-Means clustering (`models/scaler_new.pkl`, `models/kmeans_model_new.pkl`):

| Column | Type / Unit | Description |
|---|---|---|
| `literacy_rate_pct` | Percentage (0–100) | State literacy rate (Census). |
| `urban_pct` | Decimal ratio (0–1) | Share of population living in urban areas (e.g. `0.1129` = 11.29%). |
| `pop_density_per_sq_km` | People / km² | Population density per square kilometer. |
| `gsdp_growth_current_pct_2022_23` | Percentage | Year-over-year GSDP growth at current prices (FY 2022–23). |
| `unemp_rate_2023_24` | Percentage | Unemployment rate (FY 2023–24). |
| `youth_pct_of_population` | Percentage (0–100) | Share of population aged 15–29. |
| `pmkvy_rate_per_lakh_youth` | Count per 100,000 youth | PMKVY-trained youth (FY 2023–24) normalized per lakh youth population. |

---

## Reproducibility

1. Data audit, joining, initial feature engineering, and scaling: [`Notebooks/IAC_Master_ML_Dataset.ipynb`](../Notebooks/IAC_Master_ML_Dataset.ipynb)
2. Final K-Means evaluation (Elbow Method & Silhouette Score for `K = 2..6`), cluster selection (`K = 4`), and model export: [`Notebooks/KMeans_final_model_agentic_AI.ipynb`](../Notebooks/KMeans_final_model_agentic_AI.ipynb)

> **Important Note on Units:** In `clean_census.csv`, `rural_pct`, `urban_pct`, and `decadal_growth_rate` are stored as decimal ratios (`0–1`), whereas `literacy_rate_pct`, `youth_pct_of_population`, `gsdp_growth_current_pct_2022_23`, and `unemp_rate_2023_24` are stored as percentage points (`0–100`). `pmkvy_rate_per_lakh_youth` is a rate per 100,000 youth, not a percentage.
