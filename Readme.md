# Alzheimer's Disease Diagnosis Prediction (Apache Spark MLlib)

A machine learning project built with **PySpark** and **Spark MLlib** to predict whether an Alzheimer's diagnosis is required (`DiagnosisRequired`: `Yes` / `No`) from patient demographic, lifestyle, medical history, and cognitive assessment data.

---

## Project Overview

This project builds an end-to-end distributed ML workflow in [Spark.ipynb](Spark.ipynb) using a **Random Forest Classifier** inside a Spark ML `Pipeline` (`VectorAssembler` → `StandardScaler` → `RandomForestClassifier`).

Unlike a plain scikit-learn project that serializes a single `.pkl` file with `joblib`, Spark ML models are JVM-backed and saved as a directory (`neuro_rf_pipeline/`) containing pipeline metadata and stage artifacts (Parquet/JSON files).

---

## Dataset

- **Source file:** `alzheimers_disease_rawdata(33cols).csv` (stored compressed in git as `alzheimers_disease_rawdata(33cols).csv.zip`)
- **Size:** `2,149` rows × `33` columns (`32` input features + `1` binary target)
- **Target column:** `DiagnosisRequired`
  - `No` (`0`): `1,389` rows (`64.6%`)
  - `Yes` (`1`): `760` rows (`35.4%`)
- **Missing values handled:** `Gender` (`19` missing → mode), `MMSE` (`22` missing → mean). `EducationLevel` already uses the string `'None'` for no formal education (`446` rows).
- **Feature groups:**
  - Demographics: `Age`, `Gender`, `Ethnicity`, `EducationLevel`
  - Lifestyle & vitals: `BMI`, `Smoking`, `AlcoholConsumption`, `PhysicalActivity`, `DietQuality`, `SleepQuality`, `SystolicBP`, `DiastolicBP`
  - Lipids: `CholesterolTotal`, `CholesterolLDL`, `CholesterolHDL`, `CholesterolTriglycerides`
  - Medical history: `FamilyHistoryAlzheimers`, `CardiovascularDisease`, `Diabetes`, `Depression`, `HeadInjury`, `Hypertension`
  - Cognitive & behavioral: `MMSE`, `FunctionalAssessment`, `ADL`, `MemoryComplaints`, `BehavioralProblems`, `Confusion`, `Disorientation`, `PersonalityChanges`, `DifficultyCompletingTasks`, `Forgetfulness`

---

## ML Pipeline (`Spark.ipynb`)

| Step | Description |
| :--- | :--- |
| **Step 0** | Clears any conflicting `SPARK_HOME` env var and sets absolute paths (`CSV_PATH`, `MODEL_PATH`). |
| **Step 1** | Starts a local `SparkSession` (`local[*]`, 4 GB driver memory) and loads the CSV with schema inference. |
| **Step 2** | Handles missing values (`MMSE` via Spark `Imputer` mean, `Gender` via mode, defensive fill on `EducationLevel`). |
| **Step 3** | Encodes 15 binary `Yes`/`No` columns + `Gender` to `0`/`1`, and label-encodes `Ethnicity` and `EducationLevel` via `StringIndexer` (`alphabetAsc`). |
| **Step 4** | Selects all 32 numeric feature columns and ensures `DiagnosisRequired` is an integer label. |
| **Step 5** | Defines `VectorAssembler` (`features_raw`) and `StandardScaler` (`features`, `withMean=True`, `withStd=True`). |
| **Step 6** | Exploratory Data Analysis — histograms (`Age`, `MMSE`), target pie chart (also saved as `risk_pie_chart.png`), box plots (`SystolicBP`, `DiastolicBP`), and a 33×33 Pearson correlation heatmap computed via Spark ML. |
| **Step 7** | Imports Spark MLlib pipeline, classifier, and evaluator classes; sets `label_col = "DiagnosisRequired"`. |
| **Step 8** | Splits data 80/20 (`randomSplit([0.8, 0.2], seed=42)`) → `1,769` train rows, `380` test rows. |
| **Step 9** | Fits `Pipeline(stages=[assembler, scaler, rf])` with `RandomForestClassifier(numTrees=100, maxDepth=10, seed=42)`. |
| **Step 10** | Evaluates on test data: Accuracy, Weighted Precision, Weighted Recall, F1 Score, and ROC-AUC. |
| **Step 11** | Builds a distributed 2×2 confusion matrix (`groupBy` + `pivot`) and plots it with Seaborn. |
| **Step 12** | Saves the fitted `PipelineModel` to `neuro_rf_pipeline/` and reloads it in **Step 12b** to verify predictions. |

---

## Model Performance

Results from the latest run of [Spark.ipynb](Spark.ipynb) (`1,769` train / `380` test split):

| Metric | Score |
| :--- | :--- |
| **Accuracy** | `0.9447` |
| **Weighted Precision** | `0.9449` |
| **Weighted Recall** | `0.9447` |
| **F1 Score** | `0.9442` |
| **ROC-AUC** | `0.9508` |

> **Note:** `Imputer`, `StringIndexer`, and the `Gender` mode are currently fit before `randomSplit`, which introduces minor train/test leakage. `EducationLevel` is also indexed alphabetically rather than ordinally. Both are worth keeping in mind if extending the project further.

---

## Project Structure

```text
.
├── Spark.ipynb                                # Main PySpark ML training & EDA notebook
├── alzheimers_disease_rawdata(33cols).csv.zip # Compressed dataset tracked in git
├── alzheimers_disease_rawdata(33cols).csv     # Extracted dataset (gitignored)
├── neuro_rf_pipeline/                         # Saved Spark ML PipelineModel (metadata + stages)
├── app.py                                     # Streamlit web app (32-feature binary UI)
├── risk_pie_chart.png                         # Generated EDA chart (gitignored)
├── requirements.txt                           # Python dependencies
├── .gitignore
└── Readme.md
```

---

## Tech Stack

- **Python** (`3.14` used during development)
- **Apache Spark / PySpark** (`4.3.0`) & **OpenJDK** (`17+`)
- **Pandas**, **NumPy**, **Matplotlib**, **Seaborn**
- **Streamlit** (web UI)
- **ipykernel** (Jupyter notebook kernel)

---

## Execution Guide

### Prerequisites
- **Git**
- **Python 3.x** (with `venv` support)
- **Java JDK 17+** (required by PySpark — verify with `java -version`)
- **Jupyter** (VS Code Jupyter extension or JupyterLab/Notebook)

### Clone the repository
```bash
git clone <your-github-repo-url>
cd <repo-folder>
```
### Option 1: Directly Use the Trained Model

### (i) Create and activate a virtual environment
**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### (ii) Install dependencies
```bash
pip install -r requirements.txt
```
### (iii) Launch the Streamlit app
Make sure your `venv` is active (or invoke `./venv/bin/streamlit`) so Streamlit uses the environment that has `pyspark` installed:

```bash
streamlit run app.py
```

---

### Option 2: Make the Whole Project from Scratch

### (i) Extract the dataset
The raw CSV is gitignored, so extract it from the zip archive in the project root and also delete the pre-trained model (`neuro_rf_pipeline`):
Confirm that `alzheimers_disease_rawdata(33cols).csv` sits in the same folder as `Spark.ipynb`.

#### --> Repeat first two steps from option 1.

### (ii). Run the notebook (`Spark.ipynb`)
1. Open `Spark.ipynb` in VS Code (or Jupyter).
2. Select the **`venv`** Python interpreter/kernel.
3. Click **Run All** (or execute Step 0 through Step 12b in order).
This will:
- Load, clean, encode, and analyze the dataset with Spark.
- Display all EDA plots, evaluation metrics, and the confusion matrix.
- Save `risk_pie_chart.png` and create `neuro_rf_pipeline/`.

### (iii) Launch the Streamlit app
Make sure your `venv` is active (or invoke `./venv/bin/streamlit`) so Streamlit uses the environment that has `pyspark` installed:

```bash
streamlit run app.py
```

---

## Troubleshooting

- **`JAVA_GATEWAY_EXITED` / Java not found:** Install OpenJDK 17 (e.g., `brew install openjdk@17` on macOS) and ensure `java -version` works in your terminal.
- **Wrong Spark version loaded:** Step 0 already calls `os.environ.pop("SPARK_HOME", None)` so PySpark uses the version installed inside `venv` instead of a global Spark installation.
- **`Model folder 'neuro_rf_pipeline' not found`:** Run `Spark.ipynb` through **Step 12** to generate the folder in the project root.
- **`FutureWarning: PySpark does not yet fully support pandas >= 3.0.0`:** Informational warning from newer Pandas versions; the notebook runs fine, or you can pin `pandas<3.0` in `requirements.txt` if you want to silence it.
