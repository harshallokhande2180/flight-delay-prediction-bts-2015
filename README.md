# BTS 2015 Flight On-Time Dataset: End-to-End Data Engineering & ML Pipeline

This project transforms raw U.S. Bureau of Transportation Statistics (BTS) Airline On-Time Performance archives (`ONTIME.TD.2015*.asc`) into a clean, structured dataset (`bts_2015_structured.csv`), an ML-ready preprocessed dataset (`bts_2015_preprocessed.csv`), optional Excel export (`flight_dataset_1.xlsx`), and a scikit-learn modeling pipeline covering **dimensionality reduction (PCA)** and **hyperparameter tuning (`GridSearchCV` and `RandomizedSearchCV`)**.

---

## 1. Repository Files & Pipeline Architecture

| File | Role | Details |
| :--- | :--- | :--- |
| `extract_bts.py` | Step 1: Raw Extraction | Reads 11 monthly pipe-delimited `.asc` files (`201501`–`201511`, excluding `201512`) in 500k chunks and merges them into `bts_2015_jan_nov.csv`. |
| `prepare_bts_dataset.py` | Step 2: Structuring & Cleaning | Assigns the 65 BTS column names, cleans sentinel `0`s into `NaN`, parses dates/times, builds `bts_2015_structured.csv` (36 columns), and supports streaming Excel export (`flight_dataset_1.xlsx`) + baseline ML. |
| `preprocess_bts_dataset.py` | Step 3: ML Preprocessing | Filters operated non-diverted flights, removes post-departure leakage columns, handles missing/invalid values, engineers cyclical features, and outputs `bts_2015_preprocessed.csv` (21 columns). |
| `train_ml_models.py` | Step 4: ML Algorithms & Tuning | Trains `LogisticRegression`, `RandomForestClassifier`, and `HistGradientBoostingClassifier`, compares **PCA** vs. non-PCA performance, tunes via **`GridSearchCV`** and **`RandomizedSearchCV`**, and writes `ml_experiment_results.csv`. |
| `BTS_Dataset_Documentation.docx` | Full Word Report | Detailed Word documentation covering before/after comparison, schemas, statistics, and source code. |
| `requirements.txt` | Dependencies | Python packages (`pandas`, `numpy`, `scikit-learn`, `openpyxl`). |

---

## 2. Dataset Evolution: Before vs. Now

### Stage A — Raw Combined CSV (`bts_2015_jan_nov.csv`)
* **Size / Rows:** `911,710,705` bytes (~869.48 MB) | `5,339,849` rows (Jan–Nov 2015)
* **Format Issues:**
  * **No header row** (`65` unnamed columns, indices `0`–`64`).
  * Dates stored as raw `YYYYMMDD` strings (e.g., `20150101`).
  * Scheduled & actual times stored as raw `HHMM` integers (e.g., `900`, `1237`) where standard subtraction is invalid.
  * Cancelled flights and unreached diversions stored sentinel `0`s in `DEP_TIME`, `ARR_TIME`, `AIR_TIME`, `TAXI_OUT`, `TAXI_IN`, etc.
  * Included `30` mostly empty diversion-leg columns (`DIV1_*`–`DIV5_*`) and duplicate `OAG_*` schedule columns.

### Stage B — Structured Dataset (`bts_2015_structured.csv`)
* **Size / Rows:** `206,864,079` bytes (~197.28 MB) | `1,500,000` data rows + header (`36` named columns)
* **Months Covered:** January (`469,968`), February (`429,191`), March (`504,312`), April partial (`96,529`).
* **Operational Breakdown:**
  * Cancelled (`CANCELLED == 1`): `44,061` flights (`2.94%`)
  * Diverted (`DIVERTED == 1`): `3,837` flights (`0.26%`)
  * Valid `IS_DELAYED_15` flights: `1,452,440` (`302,631` delayed $\ge 15$ min [`20.84%`] vs. `1,149,809` on-time [`79.16%`])
* **Transformations Applied (`prepare_bts_dataset.py`):**
  1. Mapped all `65` raw indices (`RAW_COLUMNS`) to explicit BTS field names.
  2. Split `FL_DATE` into integer `YEAR`, `MONTH`, and `DAY`.
  3. Created binary status flags `CANCELLED` (from `CANCELLATION_CODE`) and `DIVERTED` (from `DIV_AIRPORT_LANDINGS > 0`).
  4. Converted raw sentinel `0`s in actual execution columns (`ACTUAL_EXECUTION_COLS`) to `NaN` for cancelled flights and diversions that never reached their destination (e.g., `DIV_AIRPORT_LANDINGS == 9`).
  5. Converted `CRS_DEP_TIME` and `CRS_ARR_TIME` (`HHMM`, handling `2400`) into `CRS_DEP_HOUR`, `CRS_DEP_MIN_OF_DAY`, `CRS_ARR_HOUR`, and `CRS_ARR_MIN_OF_DAY`.
  6. Added binary classification target `IS_DELAYED_15` (`1` if `ARR_DELAY >= 15`, `0` otherwise, `NA` for cancelled/diverted flights).

### Stage C — ML-Preprocessed Dataset (`bts_2015_preprocessed.csv`)
* **Size / Rows:** `149,793,824` bytes (~142.85 MB) | `1,452,440` clean rows + header (`21` columns)
* **Transformations Applied (`preprocess_bts_dataset.py`):**
  1. Filtered to operated, non-diverted flights with non-null `IS_DELAYED_15`.
  2. Removed all post-departure leakage columns (`DEP_TIME`, `DEP_DELAY`, `TAXI_OUT`, `WHEELS_OFF`, `WHEELS_ON`, `TAXI_IN`, `AIR_TIME`, `ACTUAL_ELAPSED_TIME`, `ARR_TIME`, `ARR_DELAY`, and the 5 delay-cause columns).
  3. Removed rows with missing identifiers or invalid `CRS_ELAPSED_TIME <= 0`.
  4. Engineered pre-flight features:
     * `IS_WEEKEND` (`1` for Saturday/Sunday, `0` otherwise)
     * Cyclical sine/cosine encodings (`DEP_MIN_SIN`, `DEP_MIN_COS`, `ARR_MIN_SIN`, `ARR_MIN_COS`, `MONTH_SIN`, `MONTH_COS`, `DOW_SIN`, `DOW_COS`)

---

## 3. Preprocessed Schema (`bts_2015_preprocessed.csv` — 21 Columns)

| Columns | Type | Description |
| :--- | :--- | :--- |
| `MONTH`, `DAY`, `DAY_OF_WEEK`, `IS_WEEKEND` | Integer | Calendar features and weekend indicator. |
| `CARRIER`, `ORIGIN`, `DEST` | String | Operating carrier IATA code and origin/destination airport codes. |
| `CRS_DEP_HOUR`, `CRS_DEP_MIN_OF_DAY` | Integer | Scheduled departure hour (`0–23`) and minutes since midnight (`0–1439`). |
| `CRS_ARR_HOUR`, `CRS_ARR_MIN_OF_DAY` | Integer | Scheduled arrival hour (`0–23`) and minutes since midnight (`0–1439`). |
| `CRS_ELAPSED_TIME` | Integer | Scheduled flight duration in minutes (`> 0`). |
| `DEP_MIN_SIN`, `DEP_MIN_COS`, `ARR_MIN_SIN`, `ARR_MIN_COS` | Float | Cyclical 24-hour sine/cosine encodings for departure and arrival times. |
| `MONTH_SIN`, `MONTH_COS`, `DOW_SIN`, `DOW_COS` | Float | Cyclical calendar encodings for month and day of week. |
| `IS_DELAYED_15` | Binary (`0`/`1`) | Target variable: `1` if arrival delay $\ge 15$ minutes, `0` otherwise. |

---

## 4. Machine Learning Pipeline (`train_ml_models.py`)

To avoid data leakage, all encoders and scalers (`FrequencyEncoder` for high-cardinality `ORIGIN`/`DEST`, `OneHotEncoder` for `CARRIER`, `OrdinalEncoder`, `SimpleImputer`, and `StandardScaler`) are fit strictly on the chronological **80% training split** and evaluated on the **20% held-out future split**:

1. **Baseline Models:**
   * `LogisticRegression` (`class_weight="balanced"`)
   * `RandomForestClassifier` (`n_estimators=100, max_depth=14, class_weight="balanced"`)
   * `HistGradientBoostingClassifier`
2. **Dimensionality Reduction (PCA):**
   * Compares `LogisticRegression` and `RandomForestClassifier` **with vs. without `PCA(n_components=0.95)`** (retaining 95% explained variance on scaled dense features).
3. **Hyperparameter Tuning:**
   * **`GridSearchCV`** (3-fold `StratifiedKFold`, `roc_auc` scoring) tuning `PCA` variance threshold (`0.90`, `0.95`) and `LogisticRegression` (`C`, `class_weight`).
   * **`RandomizedSearchCV`** (3-fold `StratifiedKFold`, `roc_auc` scoring) tuning `HistGradientBoostingClassifier` (`learning_rate`, `max_iter`, `max_leaf_nodes`, `min_samples_leaf`, `l2_regularization`).
4. **Output:** Prints test metrics (`Accuracy`, `Precision`, `Recall`, `F1`, `ROC_AUC`, `Train_Time_Sec`) and saves the ranked comparison table to `ml_experiment_results.csv`.

---

## 5. How to Run

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Step-by-Step Execution
1. **Extract raw `.asc` files into raw CSV** *(requires `raw/ontime.td.2015*.asc`)*:
   ```bash
   python extract_bts.py
   ```
2. **Convert raw CSV into structured dataset (`bts_2015_structured.csv`)**:
   ```bash
   python prepare_bts_dataset.py
   # Optional: limit rows with --max-rows 1500000
   # Optional: export single-sheet Excel (max 1,048,575 rows) with --excel
   ```
3. **Preprocess structured dataset into ML-ready CSV (`bts_2015_preprocessed.csv`)**:
   ```bash
   python preprocess_bts_dataset.py
   ```
4. **Run ML algorithms, PCA dimensionality reduction, GridSearchCV & RandomizedSearchCV**:
   ```bash
   python train_ml_models.py
   # Default uses a 100,000-row stratified sample for fast CV; pass --sample-rows 0 for all rows
   ```

---

## 6. Compressed Data Archives & GitHub Storage
GitHub enforces a **100 MB per-file limit** for standard Git pushes. To stay cleanly under this limit without needing Git LFS quotas, the large CSV datasets are included in compressed `.zip` form:
* `bts_2015_structured.csv.zip` (**45.09 MB**, compresses the 197.28 MB `bts_2015_structured.csv`)
* `bts_2015_preprocessed.csv.zip` (**17.64 MB**, compresses the 142.85 MB `bts_2015_preprocessed.csv`)
* `ONTIME.TD.201501.*.zip` – `ONTIME.TD.201511.*.zip` (11 monthly raw archives, 13.36–16.36 MB each, used to regenerate `bts_2015_jan_nov.csv`)

Unzip before running the scripts (PowerShell / Bash):
```powershell
Expand-Archive bts_2015_structured.csv.zip -DestinationPath .
Expand-Archive bts_2015_preprocessed.csv.zip -DestinationPath .
```
