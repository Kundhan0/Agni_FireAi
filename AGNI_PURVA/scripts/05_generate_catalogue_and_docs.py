#!/usr/bin/env python3
"""
Generate:
1. dataset_catalogue.xlsx (Section 7 exact 20 columns + Model Suitability + Category Coverage)
2. Dataset-specific READMEs for DS01-DS21 + category READMEs + root README.md
3. Comprehensive Markdown reports in reports/ (Quality, Labels, ML Suitability, Splits, Gaps)
"""

import json
from pathlib import Path
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

BASE_DIR = Path("/home/kundhan/Documents/data_FirePrediction")
ANALYSIS_DIR = BASE_DIR / "analysis"
REPORTS_DIR = BASE_DIR / "reports"
DATASETS_DIR = BASE_DIR / "datasets"
READMES_DIR = DATASETS_DIR / "READMEs"
SPLIT_MANIFEST = BASE_DIR / "processed" / "train_test_splits" / "split_manifest.csv"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
READMES_DIR.mkdir(parents=True, exist_ok=True)

qm = json.loads((ANALYSIS_DIR / "data_quality_metrics.json").read_text())
raw_insp = json.loads((ANALYSIS_DIR / "raw_inspection_summary.json").read_text())
dl_man = json.loads((BASE_DIR / "raw" / "download_manifest.json").read_text())
splits_df = pd.read_csv(SPLIT_MANIFEST)
labels_sum = json.loads((BASE_DIR / "labels" / "labels_summary.json").read_text())

# Curated verified metadata per dataset (grounded in API metadata + raw inspection)
META = [
    {
        "id": "DS01_industrial_hall_fire",
        "name": "Industrial Hall Multi-Sensor Fire Dataset",
        "source": "Mendeley Data (Otto von Guericke University Magdeburg)",
        "url": "https://data.mendeley.com/datasets/yghykzm4km/1",
        "licence": "CC BY 4.0",
        "fmt": "CSV (raw) / Parquet (cleaned)",
        "orig_features": 23,
        "sensors": "Temperature, Humidity, CO, CO2, H2, VOC (Raw), PM0.5/PM1.0/PM2.5/PM4.0/PM10",
        "freq": "~0.1-1 Hz (irregular across 9 nodes)",
        "fire": "Yes (Wood, Candles, Lunts, Cable)",
        "normal": "Yes (Background, 207,298 rows)",
        "nuisance": "Yes (Fog/Smoke, Deodorant, Ethanol, CO, Exhaust, Green Waste, Welding, Abrasive Cutting)",
        "pre_ign": "Yes (Outgasing, Short_Cicuit stages before Ignition)",
        "ign_ts": "Yes (Derived per experiment from progress_label == 'Ignition')",
        "raw_miss": "3.67% (anomaly_scenario 83.7% null on normal; 0% on active sensor cols)",
        "quality": "High (minor label inconsistency: CO & Ethanol marked nuisance=0 in raw despite nuisance status)",
        "status": "Downloaded & Verified",
        "suitability": "Primary: Multi-sensor Fusion, LSTM/GRU, 1D-CNN, RF/XGBoost, Isolation Forest, Autoencoder",
        "remarks": "Unventilated 10x22x8m industrial hall, 9 distributed nodes; preserves timezone +02:00.",
        "categories": ["B (Fire)", "C (Smoke/Gas)", "D (Nuisance)", "A (Normal Background)"],
        "facility": "OVGU Industrial Hall (10x22x8 m)",
        "limitations": "CO & Ethanol have nuisance=0 in raw CSV despite anomaly_label=1; uncalibrated VOC_Room_RAW; single facility.",
        "ml_models": {"IF": "Yes", "RF_XGB": "Yes", "LSTM_GRU": "Yes", "CNN_1D": "Yes", "AE": "Yes", "Fusion": "Yes"},
    },
    {
        "id": "DS02_en54_distributed_fire",
        "name": "Indoor Distributed Multi-Sensor Fire Dataset (EN54 Test Room)",
        "source": "Mendeley Data (Otto von Guericke University Magdeburg)",
        "url": "https://data.mendeley.com/datasets/npk2zcm85h/2",
        "licence": "CC BY 4.0",
        "fmt": "CSV (raw, 2 versions) / Parquet (cleaned)",
        "orig_features": 19,
        "sensors": "Temperature, Humidity, CO, CO2, H2, VOC (Raw), UV, PM0.5/1.0/2.5/4.0/10",
        "freq": "~0.1-1 Hz across 9 distributed nodes",
        "fire": "Yes (Wood, Candles, Lunts, Cable)",
        "normal": "Yes (Background, 253,327 rows)",
        "nuisance": "Yes (Ethanol, Deodorant, Hairspray; 13,829 rows in v1)",
        "pre_ign": "Yes (Outgasing / Glowing stages in v2 progress_label)",
        "ign_ts": "Partial (v2 has progress_label=='Ignition' without Date column; v1 has Date without progress_label)",
        "raw_miss": "0.00%",
        "quality": "High (Note: v2 CSV drops Date timestamps and merges Nuisance into Background; standardized uses v1)",
        "status": "Downloaded & Verified",
        "suitability": "Primary Independent Facility Test / Training: Fusion, RF/XGBoost, Autoencoder, 1D-CNN",
        "remarks": "EN54 test room; ideal independent facility holdout paired with DS01 Industrial Hall.",
        "categories": ["B (Fire)", "C (Smoke/Gas)", "D (Nuisance)", "A (Normal Background)"],
        "facility": "OVGU EN54 Standard Fire Test Room",
        "limitations": "v2 drops Date timestamps and merges Nuisance into Background; v1 lacks experiment repetition IDs.",
        "ml_models": {"IF": "Yes", "RF_XGB": "Yes", "LSTM_GRU": "Yes (v1)", "CNN_1D": "Yes", "AE": "Yes", "Fusion": "Yes"},
    },
    {
        "id": "DS03_small_scale_fire",
        "name": "Indoor Fire Dataset of Multi Sensor Data (Small-Scale Test Chamber)",
        "source": "Mendeley Data (Otto von Guericke University Magdeburg)",
        "url": "https://data.mendeley.com/datasets/m85f9h6g9j/1",
        "licence": "CC BY 4.0",
        "fmt": "CSV (raw) / Parquet & CSV (cleaned)",
        "orig_features": 32,
        "sensors": "Temperature, Humidity, CO, CO2, H2, VOC (Raw & index), PM0.5-PM10 + Kendall-Tau trends",
        "freq": "0.1 Hz (10s relative step, 0-7240s)",
        "fire": "Yes (Heptane Flame, PU, Cable, Lunts, Candles, Wood)",
        "normal": "Yes (Ventilation, 1,219 rows)",
        "nuisance": "Yes (Pure CO & H2 gas injections without combustion, 353 rows)",
        "pre_ign": "No (intensity stages 1-4; no explicit pre-ignition timestamp)",
        "ign_ts": "No",
        "raw_miss": "6.25% (number_label & UV_Room 100% null; 0% on active sensors)",
        "quality": "Moderate-High (small sample size 2,900 rows; 2 columns 100% null)",
        "status": "Downloaded & Verified",
        "suitability": "Validation / Intensity Scaling: RF/XGBoost, Small-scale Chamber Generalization",
        "remarks": "Unventilated 2x0.8x0.6m chamber, 4 sensor nodes; includes Kendall-Tau trend features.",
        "categories": ["B (Fire)", "C (Smoke/Gas)", "F (Fire Development)"],
        "facility": "OVGU Small-Scale Chamber (2x0.8x0.6 m)",
        "limitations": "Small sample count (2,900 rows); UV_Room and number_label 100% empty; relative timestamps only.",
        "ml_models": {"IF": "Limited (small)", "RF_XGB": "Yes", "LSTM_GRU": "Limited", "CNN_1D": "Limited", "AE": "Limited", "Fusion": "Yes (Val)"},
    },
    {
        "id": "DS04_indoor_lab_fire",
        "name": "Indoor Laboratory Fire Dataset",
        "source": "Mendeley Data (Amril Nazir)",
        "url": "https://data.mendeley.com/datasets/f3mjnbm9b3/1",
        "licence": "CC BY 4.0",
        "fmt": "CSV (8 files) / Parquet & CSV (cleaned)",
        "orig_features": 9,
        "sensors": "Temperature, Humidity, MQ139 (Freon/smoke), TVOC (ppb), eCO2 (ppm)",
        "freq": "1 Hz (6 files) & 0.5 Hz (electrical_1, electrical_2)",
        "fire": "Yes (4 Electrical, 2 Carton, 2 Clothing fires)",
        "normal": "Yes (Status=0 baseline, 2,831 rows)",
        "nuisance": "No",
        "pre_ign": "Partial (Status=1 is pre-alarm developing phase after trigger; no documented pre-trigger baseline)",
        "ign_ts": "No (trigger starts at row 0; alarm_timestamp recorded when Detector==ON)",
        "raw_miss": "0.00%",
        "quality": "Moderate (inconsistent header whitespace/punctuation across CSVs; mixed 1Hz/0.5Hz; relative vs wall-clock Time)",
        "status": "Downloaded & Verified",
        "suitability": "Validation / Pre-Alarm Progression: LSTM/GRU, 1D-CNN, RF/XGBoost",
        "remarks": "Header anomalies cleaned in standardization; distinguishes electrical vs carton vs clothing fires.",
        "categories": ["B (Fire)", "C (Smoke/Gas)", "E (Electrical Fire)"],
        "facility": "Controlled Indoor Fire Laboratory",
        "limitations": "Only 8 runs (11,797 rows); no nuisance controls; electrical_3/4 use wall-clock HH:MM:SS without date.",
        "ml_models": {"IF": "No", "RF_XGB": "Yes", "LSTM_GRU": "Yes (Val)", "CNN_1D": "Yes (Val)", "AE": "No", "Fusion": "Limited"},
    },
    {
        "id": "DS05_en5420_chemical_fire_nuisance",
        "name": "Chemical Sensors for Fire Detection and Nuisance Rejection (EN-5420 & Small Chamber)",
        "source": "Zenodo (University of Barcelona / Minimax)",
        "url": "https://zenodo.org/record/5707399",
        "licence": "CC BY 4.0",
        "fmt": "ZIP of 98 CSVs + 3 DOCX / Parquet (cleaned)",
        "orig_features": 17,
        "sensors": "8x MOX (MLX/MLC/MLV/MLN at 259C & 446C), Electrochemical CO, NDIR CO2, PID (VOC)",
        "freq": "1 Hz (Large Scale) & ~10 Hz (Small Scale mSeconds)",
        "fire": "Yes (TF2 Beechwood, TF3 Cotton, PET, PVC, Cables, Electrical, Spirit, Sparkles)",
        "normal": "No separate normal file (initial baseline seconds embedded in each run)",
        "nuisance": "Yes (Air Freshener, Boiling Water/Steam, Cleaning Product, Ethanol, Gasoline, Turpentine, Vinegar, Window Cleaner)",
        "pre_ign": "Yes (Hotplate temperature ramp before smoldering emission onset)",
        "ign_ts": "No (only experiment start Seconds=1)",
        "raw_miss": "1.08% (after cleaning +/-inf in CO2 to NaN)",
        "quality": "High (Upstream bug fixed: Vinegar labeled 'Fire' in 9,279 rows; Small Scale uses mSeconds)",
        "status": "Downloaded & Verified",
        "suitability": "Primary Fire-vs-Nuisance Chemical Discrimination: LSTM/GRU, 1D-CNN, RF/XGBoost, Sensor Fusion",
        "remarks": "727,138 rows across 98 experiments (240 m2 EN-54 room + UB small chamber). Boiling water = steam nuisance!",
        "categories": ["B (Fire)", "C (Smoke/Gas)", "D (Nuisance)"],
        "facility": "Minimax 240m2 EN-54 Fire Room + UB Small Chamber",
        "limitations": "CO2 contains +/-inf glitches in raw CSVs; no PM or temperature column in CSVs; Vinegar typo & case mismatches.",
        "ml_models": {"IF": "No (no normal-only)", "RF_XGB": "Yes", "LSTM_GRU": "Yes", "CNN_1D": "Yes", "AE": "No", "Fusion": "Yes"},
    },
    {
        "id": "DS06_nist_tn1947_smoke_alarm",
        "name": "NIST TN 1947 Data on Smoke Alarm Performance (Room & Smoke Box)",
        "source": "NIST Public Data Repository",
        "url": "https://www.nist.gov/el/fire/engineered-fire-safety/data-smoke-alarm-performance",
        "licence": "NIST Public Domain / Open License",
        "fmt": "ZIP (547 TSVs) + XLSX Summary / Parquet (cleaned)",
        "orig_features": 14,
        "sensors": "Temperature (T probe + 4x TC), RH, CO (ppm), CO2 (vol%), HCN (ppm), MIC (pA), Optical Obscuration (%/ft)",
        "freq": "1 Hz (Counter -60s to end)",
        "fire": "Yes (Flaming & Smoldering Polyurethane Foam room tests; smoke box)",
        "normal": "Yes (Pre-ignition background Counter -60s to -1s: 5,387 rows)",
        "nuisance": "Yes (Broiling Hamburgers, Frying Hamburgers, Stir-frying Vegetables, Toasting Bread)",
        "pre_ign": "Yes (Explicit -60s to -1s documented background prior to ignition/start at Counter=0)",
        "ign_ts": "Yes (Counter = 0 s)",
        "raw_miss": "4.45% (Room gas/TC cols empty during initial -60s..0s or certain runs)",
        "quality": "High (Authoritative NIST metrology; room + smoke box; alarm times in summary XLSX)",
        "status": "Downloaded & Verified",
        "suitability": "Independent Benchmark / Fire vs Cooking Nuisance: LSTM/GRU, 1D-CNN, RF/XGBoost, Pre-Ignition",
        "remarks": "90 full-scale UL 217 room tests (101,173 rows standardized) + 457 smoke-box TSVs in raw/.",
        "categories": ["B (Fire)", "C (Smoke/Gas)", "D (Nuisance)", "F (Fire Development)"],
        "facility": "NIST National Fire Research Laboratory (UL 217 Room & Smoke Box)",
        "limitations": "Room tests cover polyurethane foam + cooking nuisances (not industrial fuels); some channels sparse at t<0.",
        "ml_models": {"IF": "Limited", "RF_XGB": "Yes", "LSTM_GRU": "Yes", "CNN_1D": "Yes", "AE": "Limited", "Fusion": "Yes"},
    },
    {
        "id": "DS07_nist_fcd_nrc_cabinets",
        "name": "NIST Fire Calorimetry Database (FCD) - NRC Electrical Cabinet Fire Experiments",
        "source": "NIST Fire Calorimetry Database (mds2-2314)",
        "url": "https://www.nist.gov/el/fcd/nrc-electrical-cabinet-experiments",
        "licence": "NIST Public Domain / Open License",
        "fmt": "CSV (30 experiment files) / Parquet & CSV (cleaned)",
        "orig_features": 9,
        "sensors": "Heat Release Rate (kW), Burner HRR (kW), Exhaust Mass Flow (kg/s), O2, CO2, CO, Radiant Heat Flux (kW/m2), Ksmoke (1/m)",
        "freq": "1 Hz (Time -175s to ~2000s)",
        "fire": "Yes (Electrical cabinet fires, 54,543 rows)",
        "normal": "Yes (Pre-ignition calorimeter baseline Time < 0s, 7,806 rows)",
        "nuisance": "No",
        "pre_ign": "Yes (Documented -175s to -1s baseline before ignition at t=0)",
        "ign_ts": "Yes (Time = 0 s)",
        "raw_miss": "0.00%",
        "quality": "High (NIST laboratory calorimetry; note HRR mapped to thermal power in W)",
        "status": "Downloaded & Verified (30 of 68 tests)",
        "suitability": "Thermal Fire Development & Electrical Cabinet Risk: LSTM/GRU, Thermal HRR Forecasting",
        "remarks": "Directly models industrial electrical cabinet ignition, HRR growth, CO/CO2 yields, and smoke extinction.",
        "categories": ["F (Fire Development/Thermal)", "E (Electrical Cabinet Fire)", "B (Fire)"],
        "facility": "NIST National Fire Research Laboratory Hood Calorimeter",
        "limitations": "Measures hood exhaust calorimetry rather than inside-cabinet ambient temp/humidity; 30 of 68 subpages downloaded.",
        "ml_models": {"IF": "No", "RF_XGB": "Yes", "LSTM_GRU": "Yes", "CNN_1D": "Yes", "AE": "No", "Fusion": "Yes"},
    },
    {
        "id": "DS08_iot_smoke_detection",
        "name": "IoT Smoke Detection Dataset (Multi-Environment)",
        "source": "GitHub Mirror (ekrrems) / Orig. Kaggle (deepcontractor)",
        "url": "https://raw.githubusercontent.com/ekrrems/IoT_Smoke_Detection_Pipeline/main/smoke_detection_iot.csv",
        "licence": "CC0 / Public Domain (mirrored)",
        "fmt": "CSV / Parquet & CSV (cleaned)",
        "orig_features": 16,
        "sensors": "Temperature, Humidity, TVOC, eCO2, Raw H2, Raw Ethanol, Pressure, PM1.0, PM2.5, NC0.5/1.0/2.5",
        "freq": "1 Hz across 4 discontinuous recording sessions",
        "fire": "Yes (Fire_Alarm=1, 44,757 rows)",
        "normal": "Yes (Fire_Alarm=0, 17,873 rows)",
        "nuisance": "No explicit nuisance label (high-humidity / ambient included in normal)",
        "pre_ign": "No",
        "ign_ts": "No",
        "raw_miss": "0.00%",
        "quality": "Moderate (HIGH DATA LEAKAGE RISK: CNT & UTC encode session/label; 71.5% Fire_Alarm=1 imbalance)",
        "status": "Downloaded & Verified",
        "suitability": "Tabular Baseline & Multi-Sensor Smoke Screening (ONLY after dropping CNT and UTC)",
        "remarks": "4 discontinuous UTC sessions; must split by session_id, never randomly.",
        "categories": ["C (Smoke/Gas)", "B (Fire)"],
        "facility": "Multi-environment IoT testbed (indoor/outdoor wood & gas fires)",
        "limitations": "CNT & UTC leak label; severe positive class dominance (71.5% alarm=1); uncalibrated Raw_H2/Ethanol.",
        "ml_models": {"IF": "Yes (with caution)", "RF_XGB": "Yes (drop CNT/UTC)", "LSTM_GRU": "Limited", "CNN_1D": "Limited", "AE": "Limited", "Fusion": "Yes"},
    },
    {
        "id": "DS09_sb112_fire_smoke_gas",
        "name": "Fire, Smoke and Gas Leakage Detection Dataset (SB112)",
        "source": "Zenodo (Smart Building Edge System)",
        "url": "https://zenodo.org/record/6616632",
        "licence": "CC BY 4.0",
        "fmt": "5 XLSX workbooks / Parquet & CSV (cleaned)",
        "orig_features": 4,
        "sensors": "CO (ppm), CNG/Methane (ppm), LPG (ppm), Smoke (ppm), Flame (raw)",
        "freq": "~0.02-1 Hz asynchronous per sensor (Mar 8-11, 2022)",
        "fire": "Yes (Paper burning & moving flame triggers on Day 4)",
        "normal": "Yes (Continuous baseline Mar 8-10, 44,475 rows)",
        "nuisance": "No",
        "pre_ign": "No",
        "ign_ts": "No (only peak spike timestamps on 2022-03-11)",
        "raw_miss": "0% in raw XLSX; 55% structural sparsity in unified schema (1 sensor/row)",
        "quality": "Moderate (Asynchronous single-sensor sheets; extreme LPG outlier 1,158,225 ppm; no ground-truth label col)",
        "status": "Downloaded & Verified",
        "suitability": "Gas Leakage Baseline & Threshold Spike Analysis (CNG/Methane, LPG, CO)",
        "remarks": "One of few datasets with explicit CNG (methane) & LPG ppm measurements.",
        "categories": ["C (Smoke/Gas)", "B (Fire)"],
        "facility": "SB112 Smart Building Edge Node",
        "limitations": "Asynchronous timestamps across 5 files; LPG sensor saturates at 1.15M ppm; requires threshold-derived indexing.",
        "ml_models": {"IF": "Yes (per sensor)", "RF_XGB": "No (async)", "LSTM_GRU": "No (async)", "CNN_1D": "No", "AE": "Limited", "Fusion": "No (async)"},
    },
    {
        "id": "DS10_iot_indoor_air_quality",
        "name": "IoT-Enabled Indoor Air Quality Monitoring Dataset",
        "source": "Mendeley Data (Md Abubakar Siddique)",
        "url": "https://data.mendeley.com/datasets/5c2fwppsvs/1",
        "licence": "CC BY 4.0",
        "fmt": "XLSX + Python scripts / Parquet & CSV (cleaned)",
        "orig_features": 12,
        "sensors": "Temperature, Humidity, Pressure, Gas Resistance (BME688), PM2.5, TVOC, eCO2, VOC Index, MQ135, Voltage",
        "freq": "~0.17 Hz (1,500 rows over ~2.4 hours)",
        "fire": "No",
        "normal": "Yes (100% normal indoor monitoring, 1,500 rows)",
        "nuisance": "No",
        "pre_ign": "No",
        "ign_ts": "No",
        "raw_miss": "0.00%",
        "quality": "High (clean single session, zero missingness; short duration 2.4h)",
        "status": "Downloaded & Verified",
        "suitability": "Normal Baseline Calibration & Autoencoder Normal-Behavior Supplement",
        "remarks": "Includes BME688 gas resistance + MQ135 + PM2.5 + Voltage simultaneously.",
        "categories": ["A (Normal Industrial/Indoor)"],
        "facility": "Indoor IoT Lab (Raspberry Pi + BME688/MQ135)",
        "limitations": "Short 2.4h duration (1,500 rows); no fire or anomaly events.",
        "ml_models": {"IF": "Baseline only", "RF_XGB": "No (1 class)", "LSTM_GRU": "Limited", "CNN_1D": "No", "AE": "Yes (normal)", "Fusion": "Baseline"},
    },
    {
        "id": "DS11_uci_air_quality",
        "name": "UCI Air Quality Dataset",
        "source": "UCI Machine Learning Repository (ID 360)",
        "url": "https://archive.ics.uci.edu/dataset/360/air+quality",
        "licence": "CC BY 4.0",
        "fmt": "ZIP (CSV + XLSX) / Parquet & CSV (cleaned)",
        "orig_features": 15,
        "sensors": "CO(GT), PT08.S1(CO), NMHC, C6H6(Benzene), NOx, NO2, O3, Temperature, RH, AH",
        "freq": "Hourly (1 year, 9,357 rows)",
        "fire": "No",
        "normal": "Yes (100% ambient monitoring)",
        "nuisance": "No (urban traffic exhaust variations useful for CO baseline)",
        "pre_ign": "No",
        "ign_ts": "No",
        "raw_miss": "5.94% active cols after -200 sentinel replacement (NMHC 90.2% missing; CSV had 114 blank rows)",
        "quality": "Moderate (heavy -200 sentinel missingness; NMHC dropped after Oct 2004)",
        "status": "Downloaded & Verified",
        "suitability": "Long-Term Normal Gas Baseline & Autoencoder / Drift Study",
        "remarks": "XLSX version clean of CSV trailing blank lines; -200 converted to NaN.",
        "categories": ["A (Normal Industrial/Indoor)", "C (Gas)"],
        "facility": "Italian Urban Air Quality Station (2004-2005)",
        "limitations": "Outdoor ambient air (not factory indoor); hourly resolution too coarse for rapid fire onset; -200 sentinels.",
        "ml_models": {"IF": "Baseline", "RF_XGB": "No (1 class)", "LSTM_GRU": "Forecasting", "CNN_1D": "No", "AE": "Yes (normal)", "Fusion": "No"},
    },
    {
        "id": "DS12_uci_appliances_energy",
        "name": "UCI Appliances Energy Prediction Dataset",
        "source": "UCI Machine Learning Repository (ID 374)",
        "url": "https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction",
        "licence": "CC BY 4.0",
        "fmt": "ZIP (CSV) / Parquet & CSV (cleaned)",
        "orig_features": 29,
        "sensors": "9x Indoor Zone Temperature & RH, Outdoor T/RH/Pressure/Wind/Visibility, Appliances & Lights Energy (Wh)",
        "freq": "10-minute intervals (4.5 months, 19,735 rows)",
        "fire": "No",
        "normal": "Yes (100% normal building operation)",
        "nuisance": "No",
        "pre_ign": "No",
        "ign_ts": "No",
        "raw_miss": "0.00%",
        "quality": "High (zero missingness, uniform 10-min intervals; includes 2 random noise cols rv1, rv2)",
        "status": "Downloaded & Verified",
        "suitability": "Normal Thermal/Humidity/Power Diurnal Baseline & Autoencoder Pretraining",
        "remarks": "Useful for modeling normal HVAC/power thermal cycles over 4.5 months.",
        "categories": ["A (Normal Industrial/Indoor)", "E (Power Baseline)"],
        "facility": "Low-Energy Building, Belgium",
        "limitations": "Residential/commercial building at 10-min sampling; no faults or fires; rv1/rv2 are random variables.",
        "ml_models": {"IF": "Baseline", "RF_XGB": "Regression", "LSTM_GRU": "Yes (normal)", "CNN_1D": "Limited", "AE": "Yes (normal)", "Fusion": "Baseline"},
    },
    {
        "id": "DS13_uci_gas_sensor_drift_conc",
        "name": "UCI Gas Sensor Array Drift Dataset at Different Concentrations",
        "source": "UCI Machine Learning Repository (ID 270)",
        "url": "https://archive.ics.uci.edu/dataset/270/gas+sensor+array+drift+dataset+at+different+concentrations",
        "licence": "CC BY 4.0",
        "fmt": "ZIP (10 .dat files) / Parquet & CSV (cleaned)",
        "orig_features": 129,
        "sensors": "16 MOX Chemical Sensors x 8 features (Ethanol, Ethylene, Ammonia, Acetaldehyde, Acetone, Toluene + ppmv)",
        "freq": "Batch-sampled over 36 months (no wall-clock timestamps)",
        "fire": "No",
        "normal": "No",
        "nuisance": "Yes (Ethanol & Acetone VOC chemical vapors, 5,574 rows)",
        "pre_ign": "No",
        "ign_ts": "No",
        "raw_miss": "0.00%",
        "quality": "High (6 duplicate feature rows across batches; no timestamps; SVM-light format)",
        "status": "Downloaded & Verified",
        "suitability": "Gas Classification, Sensor Drift Compensation & Chemical Nuisance Rejection",
        "remarks": "Batch 1-10 tracks MOX sensor aging over 36 months; Ethanol/Acetone vs Ammonia/Ethylene/Toluene.",
        "categories": ["C (Gas Leakage)", "D (Nuisance/Drift)"],
        "facility": "UCSD BioCircuits Institute Gas Delivery Chamber",
        "limitations": "No timestamps; steady-state/EMA summary features rather than raw continuous time-series.",
        "ml_models": {"IF": "Yes", "RF_XGB": "Yes", "LSTM_GRU": "No (no TS)", "CNN_1D": "No", "AE": "Limited", "Fusion": "Gas-only"},
    },
    {
        "id": "DS14_skab_industrial_anomaly",
        "name": "SKAB - Skoltech Anomaly Benchmark (Industrial Water-Loop Testbed)",
        "source": "GitHub (waico/SKAB)",
        "url": "https://github.com/waico/SKAB",
        "licence": "GPL-3.0",
        "fmt": "ZIP (35 CSVs) / Parquet & CSV (cleaned)",
        "orig_features": 11,
        "sensors": "2x Accelerometer RMS (Vibration), Current, Voltage, Pressure, Temperature, Thermocouple, Volume Flow Rate",
        "freq": "1 Hz (46,806 rows across 35 runs)",
        "fire": "No",
        "normal": "Yes (anomaly-free run + normal prefixes, 33,739 rows)",
        "nuisance": "No",
        "pre_ign": "No",
        "ign_ts": "No",
        "raw_miss": "0.00%",
        "quality": "High (semicolon-delimited; well-aligned 1 Hz timestamps; anomaly + changepoint labels)",
        "status": "Downloaded & Verified",
        "suitability": "Primary Normal Industrial Operation + Equipment Fault / Vibration / Electrical Anomaly: ALL Models",
        "remarks": "Real industrial pump/valve loop with vibration, current, voltage, pressure, temperature simultaneously.",
        "categories": ["A (Normal Industrial)", "E (Equipment Fault)", "E (Vibration)"],
        "facility": "Skoltech Water Circulation Industrial Testbed",
        "limitations": "Mechanical/hydraulic valve/pump faults (no fire or gas sensors).",
        "ml_models": {"IF": "Yes", "RF_XGB": "Yes", "LSTM_GRU": "Yes", "CNN_1D": "Yes", "AE": "Yes", "Fusion": "Yes"},
    },
    {
        "id": "DS15_pmsm_inverter_fault",
        "name": "Comprehensive Dataset for Fault Detection & Diagnosis in Inverter-Driven PMSM Systems",
        "source": "Zenodo (10.5281/zenodo.13974503)",
        "url": "https://zenodo.org/record/13974503",
        "licence": "CC BY 4.0",
        "fmt": "ZIP (CSV + raw TXT + code) / Parquet & CSV (cleaned)",
        "orig_features": 26,
        "sensors": "Phase Currents Ia/Ib, DC Current IDC, DC/Driver Voltage VDC/VD, 3x Half-Bridge NTC Temps T1-T3, Power AC/DC",
        "freq": "10 Hz (10,892 rows across 9 fault scenarios F0-F8)",
        "fire": "No",
        "normal": "Yes (F0 normal operation, 4,295 rows)",
        "nuisance": "No",
        "pre_ign": "No (captures electrical overheating F6-F8 before potential thermal ignition)",
        "ign_ts": "No",
        "raw_miss": "0.007% in converted_dataset-2.csv (0% in standardized cols)",
        "quality": "High (Note: converted_dataset.csv had 17 duplicates; converted_dataset-2.csv has 0 duplicates + Timestamp)",
        "status": "Downloaded & Verified",
        "suitability": "Primary Electrical & Overheating Fault Detection: RF/XGBoost, LSTM/GRU, 1D-CNN, Autoencoder",
        "remarks": "Real hardware rig (MOSFET 3-phase inverter + PMSM): open-circuit (F1-F2), short-circuit (F3-F5), overheating (F6-F8).",
        "categories": ["E (Electrical Fault)", "E (Equipment Fault)", "F (Thermal)"],
        "facility": "PMSM Inverter Experimental Test Bench",
        "limitations": "Constant motor speed (10 rad/s); ~5 min per scenario; no smoke/gas sensors.",
        "ml_models": {"IF": "Yes", "RF_XGB": "Yes", "LSTM_GRU": "Yes", "CNN_1D": "Yes", "AE": "Yes", "Fusion": "Yes"},
    },
    {
        "id": "DS16_ball_bearing_vibration",
        "name": "Vibrations Signals of a Ball Bearing Fault During Different Operating Conditions",
        "source": "Zenodo (10.5281/zenodo.16842422)",
        "url": "https://zenodo.org/record/16842422",
        "licence": "CC BY 4.0",
        "fmt": "CSV / Parquet & CSV (cleaned)",
        "orig_features": 16,
        "sensors": "3x IFM VVB001 channels: V-RMS (m/s), a-RMS, a-Peak, Crest Factor, Temperature (C)",
        "freq": "0.0083 Hz (every 2 minutes, 21,645 rows)",
        "fire": "No",
        "normal": "Yes (State 1: recommended grease, 3,294 rows)",
        "nuisance": "No",
        "pre_ign": "No",
        "ign_ts": "No",
        "raw_miss": "0.00%",
        "quality": "Moderate-High (no explicit timestamp column in CSV; sequential 2-min intervals per state)",
        "status": "Downloaded & Verified",
        "suitability": "Bearing Degradation, Vibration & Thermal Stress Classification: RF/XGBoost, Isolation Forest, Autoencoder",
        "remarks": "7 bearing states (normal, un-greased, over-greased, inner/outer race, ball defect, abrasive particles).",
        "categories": ["E (Bearing/Vibration Fault)", "E (Equipment Fault)"],
        "facility": "0.75 kW Bonfiglioli Motor + 6204 2RS Bearing Rig",
        "limitations": "No wall-clock timestamps; coarse 2-min aggregation rather than raw high-kHz waveform.",
        "ml_models": {"IF": "Yes", "RF_XGB": "Yes", "LSTM_GRU": "Limited", "CNN_1D": "Limited", "AE": "Yes", "Fusion": "Yes"},
    },
    {
        "id": "DS17_uci_ai4i_2020_maintenance",
        "name": "AI4I 2020 Predictive Maintenance Dataset [SYNTHETIC/SIMULATED]",
        "source": "UCI Machine Learning Repository (ID 601)",
        "url": "https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset",
        "licence": "CC BY 4.0",
        "fmt": "ZIP (CSV) / Parquet & CSV (cleaned)",
        "orig_features": 14,
        "sensors": "Air Temperature (K), Process Temperature (K), Rotational Speed (rpm), Torque (Nm), Tool Wear (min)",
        "freq": "Non-temporal tabular samples (10,000 rows)",
        "fire": "No",
        "normal": "Yes (9,661 rows)",
        "nuisance": "No",
        "pre_ign": "No",
        "ign_ts": "No",
        "raw_miss": "0.00%",
        "quality": "High (Synthetic benchmark; 3.39% severe failure class imbalance; no timestamps)",
        "status": "Downloaded & Verified (Clearly Marked Synthetic)",
        "suitability": "Tabular Fault Baseline Only (RF/XGBoost, Isolation Forest) — NOT for real fire prediction",
        "remarks": "Includes Heat Dissipation Failure (HDF=115) & Power Failure (PWF=95); synthetic per Section 10 disclosure.",
        "categories": ["E (Equipment Fault - Synthetic)"],
        "facility": "Simulated Industrial Milling Process",
        "limitations": "Synthetic/simulated data (cannot substitute real measurements); no timestamps or fire/smoke sensors.",
        "ml_models": {"IF": "Yes (tab)", "RF_XGB": "Yes (tab)", "LSTM_GRU": "No (no TS)", "CNN_1D": "No", "AE": "Yes (tab)", "Fusion": "No"},
    },
    {
        "id": "DS18_electrical_grid_faults",
        "name": "Electrical Power Grid 3-Phase Fault Dataset [SIMULATED]",
        "source": "GitHub (Marvellous-Udoye/power-grid-fault-detection-and-classification)",
        "url": "https://github.com/Marvellous-Udoye/power-grid-fault-detection-and-classification",
        "licence": "Open GitHub Repository (Unspecified License)",
        "fmt": "CSV (2 files) / Parquet & CSV (cleaned)",
        "orig_features": 10,
        "sensors": "3-Phase Currents (Ia, Ib, Ic) & 3-Phase Voltages (Va, Vb, Vc)",
        "freq": "Non-timestamped samples (7,861 rows in classData.csv)",
        "fire": "No",
        "normal": "Yes (GCBA=0000, 2,365 rows)",
        "nuisance": "No",
        "pre_ign": "No",
        "ign_ts": "No",
        "raw_miss": "0% in classData.csv (22.2% in detect_dataset.csv from 2 empty Unnamed cols)",
        "quality": "Moderate (Simulated MATLAB/Simulink data; unspecified license; no timestamps)",
        "status": "Downloaded & Verified (Clearly Marked Simulated)",
        "suitability": "Electrical Short-Circuit Pattern Pretraining Only (RF/XGBoost) — NOT real factory data",
        "remarks": "6 fault patterns (No fault, LG, LL, LLG, LLL, LLLG). Standardized from clean classData.csv.",
        "categories": ["E (Electrical Fault - Simulated)"],
        "facility": "Simulated MATLAB/Simulink 3-Phase Transmission Line",
        "limitations": "Simulated data; no timestamps; unspecified GitHub license (verify before commercial deployment).",
        "ml_models": {"IF": "Yes (tab)", "RF_XGB": "Yes (tab)", "LSTM_GRU": "No", "CNN_1D": "No", "AE": "Limited", "Fusion": "No"},
    },
    {
        "id": "DS19_lora_gas_leakage",
        "name": "LoRa Sensor Network for Air Quality & Gas Leakage Events",
        "source": "Zenodo (10.5281/zenodo.5946849)",
        "url": "https://zenodo.org/record/5946849",
        "licence": "CC BY 4.0",
        "fmt": "XLSX / Parquet & CSV (cleaned)",
        "orig_features": 8,
        "sensors": "Graphene & BME Resistance (Ohm), CO/NO2 IAQ index",
        "freq": "1-min (CO node, 49 rows) & Hourly (NO2 node, 256 valid rows)",
        "fire": "No",
        "normal": "Yes (276 rows)",
        "nuisance": "No",
        "pre_ign": "No",
        "ign_ts": "No",
        "raw_miss": "89.8% padding in raw NO2 sheet; 33.4% structural sparsity in cleaned schema",
        "quality": "Low-Moderate (very small sample size 305 valid rows; heavy Excel empty-row padding in raw)",
        "status": "Downloaded & Verified",
        "suitability": "Supplementary Gas Sensor Calibration / LoRa Reference Only (too small for deep ML)",
        "remarks": "994 empty formatting rows stripped during cleaning.",
        "categories": ["C (Gas Leakage)"],
        "facility": "LoRaWAN Laboratory & Field Nodes",
        "limitations": "Only 305 valid rows after cleaning; separate sheets for CO and NO2; insufficient for standalone ML.",
        "ml_models": {"IF": "No (tiny)", "RF_XGB": "No (tiny)", "LSTM_GRU": "No", "CNN_1D": "No", "AE": "No", "Fusion": "No"},
    },
    {
        "id": "DS20_resisto_fire_sensors",
        "name": "Real-Time Dataset of Fire Sensor Measurements (Resisto Project)",
        "source": "Zenodo (10.5281/zenodo.14169469)",
        "url": "https://zenodo.org/record/14169469",
        "licence": "CC BY-NC 4.0 (Non-Commercial!)",
        "fmt": "CSV / Parquet (cleaned)",
        "orig_features": 10,
        "sensors": "Temperature (C), Humidity (%), Air Pressure (Pa -> hPa), GPS lat/lon",
        "freq": "Asynchronous multi-node telemetry (497,749 rows, 229 sensors)",
        "fire": "Yes (fire_alert_status=2: 956 rows; status=1: 4 rows)",
        "normal": "Yes (496,789 rows)",
        "nuisance": "No",
        "pre_ign": "No",
        "ign_ts": "No (only fire_alert_status)",
        "raw_miss": "0.00%",
        "quality": "Moderate (68 rows have invalid RTC timestamp '2000-01-01'; 7,526 duplicate sensor-ts; 99.8% normal imbalance)",
        "status": "Downloaded & Verified (CC BY-NC 4.0 — Research/Non-Commercial Only)",
        "suitability": "Environmental Fire Alert Baseline & Extreme-Imbalance Anomaly Detection (Non-Commercial Research)",
        "remarks": "Outdoor Doñana National Park IoT deployment; CC BY-NC 4.0 restricts commercial use.",
        "categories": ["B (Fire)", "A (Normal Environmental)"],
        "facility": "Resisto Project Field Deployment (4 sites, 229 nodes)",
        "limitations": "CC BY-NC 4.0 non-commercial license; outdoor weather (no gas/PM); 0.19% fire alert rate; 68 RTC-2000 rows.",
        "ml_models": {"IF": "Yes", "RF_XGB": "Limited (no gas/PM)", "LSTM_GRU": "Limited", "CNN_1D": "No", "AE": "Yes", "Fusion": "No"},
    },
    {
        "id": "DS21_itrust_swat_wadi_epic",
        "name": "SUTD iTrust Industrial Datasets (SWaT, WaDi, EPIC)",
        "source": "Singapore University of Technology and Design (iTrust)",
        "url": "https://www.sutd.edu.sg/itrust/itrust-labs/datasets/",
        "licence": "iTrust Terms of Use (Registration & Institutional Approval Required)",
        "fmt": "CSV / PCAP / Historian Logs (Portal Request)",
        "orig_features": 51,
        "sensors": "Industrial PLC/SCADA actuators, flow, pressure, level, 3-phase smart-grid voltage/current/power (EPIC)",
        "freq": "1 Hz (typical historian log)",
        "fire": "No",
        "normal": "Yes (Multi-day clean industrial operation)",
        "nuisance": "No",
        "pre_ign": "No",
        "ign_ts": "No",
        "raw_miss": "N/A (Not downloaded)",
        "quality": "High (Peer-reviewed industrial ICS & electric power testbeds; requires portal approval)",
        "status": "Access Request Required (Not Auto-Downloaded per Access Controls)",
        "suitability": "Future Addition: Industrial Electrical Grid (EPIC) & Process Anomaly (SWaT/WaDi) Normal Modeling",
        "remarks": "Listed in Section 3; requires formal institutional request form (~3 working days approval).",
        "categories": ["A (Normal Industrial)", "E (Electric Power EPIC)"],
        "facility": "SUTD iTrust Critical Infrastructure Testbeds",
        "limitations": "Access gated by registration/approval form; cyber-physical attacks rather than fire.",
        "ml_models": {"IF": "Yes (if acquired)", "RF_XGB": "Yes", "LSTM_GRU": "Yes", "CNN_1D": "Yes", "AE": "Yes", "Fusion": "Yes"},
    },
]


def build_excel_catalogue():
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Dataset_Catalogue"

    headers = [
        "Dataset ID", "Dataset Name", "Source", "Download URL", "Licence", "File Format",
        "Number of Records", "Number of Features", "Sensor Types", "Sampling Frequency",
        "Fire Data Available", "Normal Data Available", "Nuisance Data Available",
        "Pre-Ignition Data Available", "Ignition Timestamp Available",
        "Missing Data Percentage", "Data Quality", "Collection Status", "Suitability", "Remarks",
    ]
    ws.append(headers)

    hdr_fill = PatternFill("solid", fgColor="1F4E78")
    hdr_font = Font(color="FFFFFF", bold=True, size=10)
    thin = Side(border_style="thin", color="D9D9D9")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    for col_idx in range(1, len(headers) + 1):
        c = ws.cell(row=1, column=col_idx)
        c.fill = hdr_fill
        c.font = hdr_font
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = border

    for m in META:
        did = m["id"]
        n_rec = qm[did]["rows"] if did in qm else "N/A (Portal Request)"
        row = [
            did, m["name"], m["source"], m["url"], m["licence"], m["fmt"],
            n_rec, m["orig_features"], m["sensors"], m["freq"],
            m["fire"], m["normal"], m["nuisance"], m["pre_ign"], m["ign_ts"],
            m["raw_miss"], m["quality"], m["status"], m["suitability"], m["remarks"],
        ]
        ws.append(row)

    status_fills = {
        "Downloaded & Verified": PatternFill("solid", fgColor="E2EFDA"),
        "Access Request Required": PatternFill("solid", fgColor="FFF2CC"),
    }
    for r in range(2, ws.max_row + 1):
        st_val = str(ws.cell(row=r, column=18).value or "")
        for col_idx in range(1, len(headers) + 1):
            c = ws.cell(row=r, column=col_idx)
            c.alignment = Alignment(vertical="top", wrap_text=True)
            c.border = border
            if col_idx == 18:
                if "Downloaded" in st_val:
                    c.fill = status_fills["Downloaded & Verified"]
                elif "Access Request" in st_val:
                    c.fill = status_fills["Access Request Required"]
            if col_idx == 7 and isinstance(c.value, int):
                c.number_format = "#,##0"

    ws.freeze_panes = "C2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{ws.max_row}"
    widths = [28, 36, 28, 42, 22, 22, 16, 14, 38, 22, 24, 22, 28, 26, 24, 22, 34, 24, 36, 40]
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w

    # Sheet 2: Model Suitability Matrix
    ws2 = wb.create_sheet("Model_Suitability_Matrix")
    m_headers = ["Dataset ID", "Dataset Name", "Isolation Forest", "Random Forest / XGBoost", "LSTM / GRU", "1D CNN", "Autoencoders (Normal)", "Sensor Fusion", "Split Method"]
    ws2.append(m_headers)
    for col_idx in range(1, len(m_headers) + 1):
        c = ws2.cell(row=1, column=col_idx)
        c.fill = hdr_fill
        c.font = hdr_font
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for m in META:
        did = m["id"]
        sp_m = splits_df.loc[splits_df["dataset_id"] == did, "method"].iloc[0] if did in splits_df["dataset_id"].values else "Portal Request"
        mm = m["ml_models"]
        ws2.append([did, m["name"], mm["IF"], mm["RF_XGB"], mm["LSTM_GRU"], mm["CNN_1D"], mm["AE"], mm["Fusion"], sp_m])
    for i, w in enumerate([28, 38, 16, 20, 16, 16, 20, 16, 36], 1):
        ws2.column_dimensions[get_column_letter(i)].width = w
    ws2.freeze_panes = "B2"

    # Sheet 3: Label & Category Summary
    ws3 = wb.create_sheet("Category_Label_Summary")
    ws3.append(["Dataset ID", "Total Rows", "Normal", "Fire", "Nuisance", "Equipment Fault", "Other Anomaly", "Categories"])
    for col_idx in range(1, 9):
        c = ws3.cell(row=1, column=col_idx)
        c.fill = hdr_fill
        c.font = hdr_font
    for m in META:
        did = m["id"]
        if did in qm:
            ev = qm[did]["event_type_counts"]
            ws3.append([did, qm[did]["rows"], ev.get("normal", 0), ev.get("fire", 0), ev.get("nuisance", 0), ev.get("equipment_fault", 0), ev.get("anomaly", 0), ", ".join(m["categories"])])
    for i, w in enumerate([28, 14, 14, 14, 14, 16, 14, 42], 1):
        ws3.column_dimensions[get_column_letter(i)].width = w
    ws3.freeze_panes = "B2"

    out_xlsx = BASE_DIR / "dataset_catalogue.xlsx"
    wb.save(out_xlsx)
    print("Wrote", out_xlsx)


def write_dataset_readmes():
    for m in META:
        did = m["id"]
        q = qm.get(did, {})
        sp = splits_df[splits_df["dataset_id"] == did]
        split_md = sp[["split", "method", "rows", "experiments", "fire_rows", "nuisance_rows", "fault_rows", "normal_rows"]].to_markdown(index=False) if len(sp) else "_Not downloaded (requires portal access request)._"
        ranges_md = ""
        if q.get("sensor_ranges"):
            rows_r = [{"sensor": k, **v} for k, v in q["sensor_ranges"].items()]
            ranges_md = pd.DataFrame(rows_r).to_markdown(index=False)
        else:
            ranges_md = "_No standardized numeric ranges computed._"

        md = f"""# {did}: {m['name']}

## 1. Provenance & Licensing
- **Source / Publisher:** {m['source']}
- **Download URL:** {m['url']}
- **Licence / Access Status:** {m['licence']} ({m['status']})
- **Original Format:** {m['fmt']}
- **Facility / Experimental Setup:** {m['facility']}

## 2. Dataset Overview & Categories
- **Assigned Categories:** {", ".join(m['categories'])}
- **Total Standardized Records:** {q.get('rows', 'N/A')}
- **Original Feature Count:** {m['orig_features']}
- **Experiments / Sessions:** {q.get('experiments', 'N/A')}
- **Sampling Frequency:** {m['freq']}
- **Sensor Types:** {m['sensors']}

## 3. Event Coverage & Pre-Ignition Verification
- **Normal Conditions:** {m['normal']}
- **Fire Measurements:** {m['fire']}
- **Nuisance Scenarios:** {m['nuisance']}
- **Pre-Ignition Measurements:** {m['pre_ign']}
- **Ignition Timestamp Available:** {m['ign_ts']}

## 4. Data Quality & Limitations
- **Missing Value Summary:** {m['raw_miss']}
- **Duplicate Sensor Records:** {q.get('duplicate_sensor_records', 'N/A')}
- **Quality Assessment:** {m['quality']}
- **Known Limitations:** {m['limitations']}

## 5. Standardized Sensor Ranges (Cleaned Common Schema)
{ranges_md}

## 6. Recommended ML Models & Experiment-Disjoint Splits
- **Suitability:** {m['suitability']}
- **Model Compatibility:** {json.dumps(m['ml_models'])}

### Train / Validation / Test Split Breakdown
{split_md}

## 7. Usage
- **Raw Original Files:** `raw/` (preserved unmodified)
- **Standardized Cleaned File:** `processed/cleaned/{did}.parquet`
"""
        (READMES_DIR / f"{did}_README.md").write_text(md)

    # Category folder READMEs
    for cat_dir in sorted(DATASETS_DIR.iterdir()):
        if not cat_dir.is_dir() or cat_dir.name == "READMEs":
            continue
        pqs = sorted(cat_dir.glob("*.parquet"))
        lines = [f"# Category: `{cat_dir.name}`\n", "Standardized datasets included in this category:\n"]
        for p in pqs:
            did = p.stem
            lines.append(f"- `{p.name}` — See [README](../READMEs/{did}_README.md) ({qm.get(did, {}).get('rows', 0):,} rows)")
        (cat_dir / "README.md").write_text("\n".join(lines) + "\n")


def write_reports():
    # 1. Missing Data and Quality Report
    q_df = pd.read_csv(ANALYSIS_DIR / "data_quality_summary.csv")
    r1 = f"""# Suraksha Fire Prediction AI — Missing Data & Data Quality Report

Generated from verified programmatic inspection of all 20 downloaded datasets (`2,206,120` standardized records).

## 1. Executive Summary of Quality Findings & Upstream Bugs Caught
1. **DS01 (`yghykzm4km`) Label Contradiction:** `CO` (1,363 rows) and `Ethanol` (2,661 rows) have `fire=0.0`, `nuisance=0.0`, `anomaly_label=1.0`, while 639 `Background` rows have `nuisance=1.0`. Standardized pipeline preserves raw flags in `original_label` and maps `CO` and `Ethanol` to `nuisance` per the dataset documentation.
2. **DS02 (`npk2zcm85h`) v1 vs v2 Regression:** The v2 CSV (`304,920` rows) removed the `Date` timestamp column and merged `Nuisance` into `Background` inside `ternary_label`. Our standardized dataset uses v1 (`305,304` rows) so both UTC timestamps and `Fire` vs `Nuisance` vs `Normal` separation are preserved.
3. **DS04 (`f3mjnbm9b3`) Header & Rate Inconsistencies:** Across the 8 CSV files, column names vary (`Reading ID` vs `Reading ID#`, `Humidity` vs `Humidity%` vs `Humidity `, ` Temperature  `, ` Detector`), and sampling rate switches between `1 Hz` (6 files) and `0.5 Hz` (`electrical_1/2`). All headers were normalized during cleaning.
4. **DS05 (`zenodo.5707399`) `±inf`, Unit & Label Errors:** `CO2` contains `±inf` sensor glitches (`1.08%` cleaned to `NaN`); `Small Scale` uses `mSeconds` instead of `Seconds` (converted to seconds); `Vinegar` (`9,279` rows) was mislabeled `Type=Fire` in one file despite being a documented nuisance (`43,526` other rows labeled `Nuisance`); case typos (`cleaning Product`, `Aire Freshener`, `Cables Fire`) were normalized.
5. **DS08 (`smoke_detection_iot.csv`) Data Leakage Risk:** Features `CNT` (monotonic sample counter) and `UTC` correlate spuriously with `Fire_Alarm` sessions (`71.5%` positive imbalance). Both MUST be dropped before training.
6. **DS09 (`zenodo.6616632`) Sensor Saturation & Async Logging:** `lpg_sensor.xlsx` reaches `1,158,225 ppm` on `2022-03-11` (sensor saturation outlier); the 5 workbooks log asynchronously (`55.0%` structural sparsity when stacked into a unified table).
7. **DS11 (`AirQualityUCI`) Sentinel Values:** Uses `-200` for missing values (`NMHC(GT)` is `90.2%` missing; other sensors `3.9%–18.0%` missing), and the raw `.csv` had `114` trailing empty delimiter rows. Cleaned from `.xlsx` with `-200 -> NaN`.
8. **DS15 (`zenodo.13974503`) Duplicate Rows:** `converted_dataset.csv` contains 17 duplicate rows and lacks `Timestamp`; we standardized `converted_dataset-2.csv` (`0` duplicates, `10 Hz` `Timestamp`).
9. **DS18 (`detect_dataset.csv`) & DS19 (`DataPaperLoRaWAN.xlsx`) Padding:** `DS18/detect_dataset.csv` had `22.2%` missingness from 2 empty `Unnamed` columns; `DS19/NO2 node` had `89.8%` empty trailing rows (`994` duplicate blank rows) stripped during standardization.
10. **DS20 (`zenodo.14169469`) RTC Clock Bug & Extreme Imbalance:** `68` rows carry an unset RTC timestamp `2000-01-01` (vs `2024` for `497,681` rows); `7,526` duplicate `(time, sensor)` rows exist; only `0.19%` (`956` rows) are `fire_alert_status=2`.

## 2. Per-Dataset Quantitative Quality Table
{q_df.to_markdown(index=False)}

## 3. Visual Audit
See [16_sensor_coverage_and_missingness.png](../visualisations/16_sensor_coverage_and_missingness.png) and [15_cross_dataset_class_imbalance.png](../visualisations/15_cross_dataset_class_imbalance.png).
"""
    (REPORTS_DIR / "01_missing_data_and_quality_report.md").write_text(r1)

    # 2. Label Analysis & Class Distribution
    lbl_rows = []
    for ltype, info in labels_sum.items():
        lbl_rows.append({"label_category": ltype, "total_rows": info["total_rows_across_datasets"], "datasets_contributing": len(info["by_dataset"])})
    r2 = f"""# Suraksha Fire Prediction AI — Label Analysis & Class Distribution Report

## 1. Label Integrity Rules Enforced
- **Strict Separation of Fire vs Nuisance vs Equipment Fault:** Fire (`fire_label=1`) and Nuisance (`event_type='nuisance'`) are NEVER combined into a single positive fire label.
- **Provenance Preservation:** Every standardized row preserves its exact source label string in `original_label` alongside standardized `event_type`, `anomaly_label`, `fire_label`, and `equipment_fault_label`.
- **Pre-Ignition Honesty:** `ignition_timestamp` is populated ONLY where explicitly supported by source documentation (`DS01` `progress_label=='Ignition'`, `DS06` `Counter=0`, `DS07` `Time=0`). Alarm timestamps (`DS04`) are stored in `alarm_timestamp` and never back-inferred as ignition times.

## 2. Aggregate Label Distribution Across All 20 Datasets
{pd.DataFrame(lbl_rows).to_markdown(index=False)}

## 3. Key Class Imbalance Findings
- **Severe Positive Scarcity:** `DS20` (`0.19%` fire alerts), `DS09` (`0.06%` fire / `0.15%` gas spikes), `DS17` (`3.39%` machine failure). Require focal loss, class weights, or anomaly-detection framing (Autoencoder / Isolation Forest).
- **Positive Over-Representation:** `DS08` (`71.5%` `Fire_Alarm=1`), `DS04` (`76.0%` `Status in {{1,2}}`), `DS07` (`87.5%` `Time >= 0` fire). Require balanced evaluation metrics (PR-AUC, F1, false-alarm rate per hour on independent normal baselines like `DS10`–`DS12`, `DS14`).
- **Balanced Fire vs Nuisance Benchmarks:** `DS01`, `DS02`, `DS05`, and `DS06` provide large-scale real nuisance controls (steam/boiling water, cooking, welding, abrasive cutting, ethanol, aerosols, exhaust).
"""
    (REPORTS_DIR / "02_label_analysis_and_class_distribution.md").write_text(r2)

    # 3. Dataset Suitability & ML Mapping Report
    suit_rows = [{
        "Dataset ID": m["id"],
        "IF": m["ml_models"]["IF"],
        "RF / XGB": m["ml_models"]["RF_XGB"],
        "LSTM / GRU": m["ml_models"]["LSTM_GRU"],
        "1D CNN": m["ml_models"]["CNN_1D"],
        "Autoencoder": m["ml_models"]["AE"],
        "Sensor Fusion": m["ml_models"]["Fusion"],
    } for m in META]
    r3 = f"""# Suraksha Fire Prediction AI — Dataset Suitability & ML Model Mapping

## 1. Model-by-Model Dataset Mapping
{pd.DataFrame(suit_rows).to_markdown(index=False)}

## 2. Detailed Model Architecture Recommendations
1. **Isolation Forest (Unsupervised Anomaly Baselines):**
   - *Train on Normal:* `DS14` (`anomaly-free`), `DS01`/`DS02` (`Background`), `DS10`, `DS11`, `DS12`, `DS15` (`F0`), `DS16` (`State 1`).
   - *Evaluate Anomaly Sensitivity:* `DS01`, `DS02`, `DS14`, `DS15`, `DS16`, `DS20`.
2. **Random Forest & XGBoost (Tabular Risk Estimation & Fire-vs-Nuisance Classification):**
   - Use `processed/feature_engineered/` (rolling mean, std, `diff1` rates of change).
   - *Fire vs Nuisance vs Normal:* `DS01`, `DS02`, `DS05`, `DS06`, `DS08` (drop `CNT`/`UTC`).
   - *Equipment & Electrical Faults:* `DS14`, `DS15`, `DS16`, `DS17` (synthetic baseline only), `DS18` (simulated baseline only).
3. **LSTM & GRU (Time-Series Sequence Modeling & Early Warning):**
   - Use `processed/resampled/` and continuous per-experiment sequences from `DS01`, `DS02` (v1), `DS04`, `DS05`, `DS06` (`-60s..+`), `DS07` (`-175s..+`), `DS14`, `DS15`.
   - *Do NOT use:* `DS13`, `DS17`, `DS18` (non-sequential or batch-aggregated), `DS09` (asynchronous single-sensor streams).
4. **1D CNN (Multi-Channel Sensor Sequence Analysis):**
   - Ideal for fixed-window `1 Hz–10 Hz` multi-channel waveforms: `DS05` (8 MOX + CO + CO2 + PID), `DS01`/`DS02` (node windows), `DS06` (room smoke/gas/TC), `DS14` (vibration+current), `DS15` (10 Hz inverter currents/temps).
5. **Autoencoders (Normal Industrial Operating Behaviour):**
   - Train strictly on verified normal records (`labels/normal/` or `train` normal slices of `DS01`, `DS02`, `DS10`, `DS11`, `DS12`, `DS14`, `DS15`, `DS16`) to score reconstruction-error drift prior to alarms.
6. **Multi-Sensor Fusion Models:**
   - **Chemical + Particulate + Thermal Fusion:** `DS01` & `DS02` (CO, CO2, H2, VOC, PM, Temp, RH) + `DS06` (CO, CO2, Temp, RH, Optical Obscuration, MIC).
   - **Electromechanical + Thermal Fusion:** `DS14` (Vibration + Current + Voltage + Pressure + Temp) and `DS15` (Current + Voltage + Power + 3x Half-Bridge Temp).
"""
    (REPORTS_DIR / "03_dataset_suitability_and_ml_mapping.md").write_text(r3)

    # 4. Train/Val/Test Split Documentation
    r4 = f"""# Suraksha Fire Prediction AI — Train / Validation / Test Split Documentation

## 1. Zero-Leakage Separation Policy
- **Rule:** Complete experiments, sessions, and facilities are kept disjoint across `train`, `val`, and `test`. Rows from the same fire, nuisance, or fault experiment are **never** randomly distributed across splits.
- **Normalization Fit Isolation:** In `processed/normalized/`, z-score mean and standard deviation are computed strictly on `train` rows and applied to `val` and `test`.
- **Single-Session Baselines (`DS10`, `DS11`, `DS12`) & Monolithic Normal Classes (`DS02_Background`, `DS15_F0`, `DS16_State1`, `DS18_0000`):** Split into contiguous chronological blocks (`70%` train / `15%` val / `15%` test) so validation/test sets retain normal false-positive benchmarks without row shuffling.
- **Cross-Facility Independent Validation & Holdout Test (`validation/`):**
  - `validation/validation_datasets/`: `DS03` (Small-Scale Chamber) & `DS04` (Indoor Lab Fire).
  - `validation/independent_test_datasets/`: `DS02` (EN54 Test Room, completely independent facility from `DS01` Industrial Hall) & `DS06` (NIST UL 217 Room Tests).

## 2. Full Split Manifest (`processed/train_test_splits/split_manifest.csv`)
{splits_df.to_markdown(index=False)}
"""
    (REPORTS_DIR / "04_train_val_test_split_documentation.md").write_text(r4)

    # 5. Missing Data & Future Collection Requirements
    r5 = """# Suraksha Fire Prediction AI — Missing Data & Future Collection Requirements

## 1. Gaps Identified in Open-Access Datasets
1. **No Single Dataset Couples Electrical/Bearing Faults -> Overheating -> Pre-Ignition Outgassing -> Fire:**
   - Currently, electrical/motor/bearing fault datasets (`DS14`, `DS15`, `DS16`) measure current, voltage, vibration, and component temperature, whereas fire datasets (`DS01`, `DS02`, `DS05`, `DS06`) measure CO, CO2, H2, VOC, PM, and ambient temperature.
   - `DS07` (NIST NRC Electrical Cabinet Fires) measures cabinet fire HRR/CO/CO2/smoke after ignition, and `DS04` measures TVOC/eCO2/Temp during electrical wire fires, **but neither simultaneously logs 3-phase motor/panel current, voltage, and vibration prior to ignition**.
2. **Industrial Hydrogen & Methane Leaks Co-Located with Thermal/Smoke Sensors:**
   - `DS09` provides CNG (methane) & LPG but lacks temperature, humidity, PM, and labeled ground-truth events; `DS01`–`DS03` provide H2 in fires but not pressurized industrial H2/CH4 pipeline leaks.
3. **Industrial-Specific Nuisance Aerosols (High-Pressure Steam, Oil Mist, Coal/Grain Dust):**
   - `DS01` covers welding, abrasive cutting, fog, exhaust, deodorant, ethanol; `DS05` covers boiling water (steam), cleaning agents, gasoline, turpentine; `DS06` covers cooking nuisances. However, **heavy industrial oil mist, hydraulic fluid aerosol, and airborne metallic/coal dust** are underrepresented.
4. **Access-Gated Industrial ICS & Power Datasets:**
   - **SUTD iTrust (SWaT, WaDi, EPIC)** requires formal institutional registration and ~3 working days approval; not auto-downloaded to respect access controls.

## 2. Recommended Future Data Collection (Safety-Controlled)
All physical data collection must be performed strictly by qualified industrial or fire-testing laboratory partners with engineered containment, suppression, and gas-exhaust controls (never uncontrolled experiments):
1. **Controlled Electrical Panel / Motor-Drive Pre-Ignition Rig:** Log 3-phase current, voltage, vibration, surface NTC/IR temperature, AND co-located CO, H2, VOC, PM2.5, and smoke obscuration from healthy load -> overload/short-circuit overheating -> insulation outgassing -> incipient smoldering -> suppression.
2. **Industrial Nuisance Campaign:** Capture multi-sensor signatures (CO, H2, VOC, PM1/2.5/10, Temp, RH) for industrial steam leaks, arc/TIG welding, CNC coolant mist, diesel forklift exhaust, and industrial solvents inside an active facility (non-destructive).
3. **Formal Access Requests:** Submit institutional requests for **SUTD iTrust EPIC** (smart grid normal/fault power telemetry) and **SWaT/WaDi** to expand Category A/E normal industrial baselines.
4. **Commercial Licensing Review:** Note that `DS20` (Resisto) is licensed **CC BY-NC 4.0** (non-commercial) and `DS18` has an unspecified GitHub license; exclude or replace before commercial Suraksha deployment.
"""
    (REPORTS_DIR / "05_missing_data_and_future_collection_requirements.md").write_text(r5)


def write_root_readme():
    tot_rows = sum(q["rows"] for q in qm.values())
    md = f"""# Suraksha Industrial Fire Prediction AI — Curated Dataset Collection

Comprehensive, verified, quality-checked, and standardized multi-modal dataset collection for the **Suraksha Fire Prediction AI** module.

- **Datasets Collected & Verified:** 20 open-access datasets (`{tot_rows:,}` standardized records) + 1 gated reference (`DS21` SUTD iTrust SWaT/WaDi/EPIC, documented as Access Request Required).
- **Coverage:** Categories A (Normal Industrial), B (Fire Sensor & Pre-Ignition), C (Smoke & Gas Leakage), D (Nuisance Rejection), E (Electrical, Motor & Bearing Faults), F (Thermal & Fire Calorimetry).

## Directory Layout
- `raw/` — Unmodified original downloaded files (`csv/`, `excel/`, `other_formats/`) + `download_manifest.json` (with SHA256 checksums).
- `datasets/` — Standardized Parquet datasets organized into the 10 functional category folders + `READMEs/` for every dataset.
- `labels/` — Class-indexed Parquet slices (`normal/`, `anomaly/`, `fire/`, `nuisance/`, `equipment_fault/`, `uncertain/`) + `labels_summary.json`.
- `processed/` — `cleaned/` (Section 6 Common Data Format), `normalized/` (train-fitted z-score), `resampled/` (5s uniform time-series), `feature_engineered/` (deltas & rolling stats), and `train_test_splits/` (experiment-disjoint splits).
- `validation/` — Independent facility/chamber validation (`DS03`, `DS04`) and test datasets (`DS02`, `DS06`).
- `analysis/` — JSON & CSV schema audits, quality metrics, and timestamp consistency checks.
- `visualisations/` — 16 analytical PNG figures covering time-series, fire vs nuisance, HRR, faults, class imbalance, and sensor coverage.
- `reports/` — 5 detailed engineering reports (Quality, Labels, ML Model Suitability, Split Documentation, Future Collection Gaps).
- `scripts/` — Reproducible Python pipeline (`01_download_datasets.py` through `05_generate_catalogue_and_docs.py`).
- `dataset_catalogue.xlsx` — Complete Excel catalogue with all 20 required fields, Model Suitability Matrix, and Category Summary.
"""
    (BASE_DIR / "README.md").write_text(md)


def main():
    build_excel_catalogue()
    write_dataset_readmes()
    write_reports()
    write_root_readme()
    print("All catalogue, READMEs, and reports generated successfully!")


if __name__ == "__main__":
    main()
