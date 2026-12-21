# Used Car Price Prediction

![Python](https://img.shields.io/badge/Python-3.12-blue)
![pandas](https://img.shields.io/badge/pandas-3.x-150458)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626)
![License](https://img.shields.io/badge/License-MIT-green)

## 1. Project Title

**Used Car Price Prediction**: regression and classification of used car selling prices with scikit-learn.

## 2. Project Overview

This project uses a dataset of 8,128 used car listings to solve two supervised learning problems:

- **Regression:** predict the exact `selling_price` of a car.
- **Classification:** predict the price band of a car, either above or below the average price (binary) or as Low, Medium, or High (three classes).

The work covers data cleaning, feature engineering, a leakage-safe preprocessing pipeline, eight algorithms, and both a single held-out test split and 5-fold cross-validation.

## 3. Project Objectives

- Clean real-world listing data, including values stored as text with units and illogical entries.
- Engineer features that capture model, age, power, usage, and ownership history.
- Build preprocessing that is fitted only on training data.
- Compare linear, regularized, tree-based, distance-based, probabilistic, and margin-based models on both tasks.
- Check model stability with cross-validation, not only a single split.

## 4. Dataset Description

The file `data/car_details_v3.csv` contains **8,128 rows and 13 columns** describing used cars listed for sale.

| Column | Description | Example |
| :--- | :--- | :--- |
| `name` | Full car name: brand, model, and variant | `Maruti Swift Dzire VDI` |
| `year` | Manufacturing or model year (range 1983 to 2020) | `2014` |
| `selling_price` | Listed selling price (**target** for regression) | `450000` |
| `km_driven` | Distance driven, in kilometers | `145500` |
| `fuel` | `Diesel`, `Petrol`, `LPG`, or `CNG` | `Diesel` |
| `seller_type` | `Individual`, `Dealer`, or `Trustmark Dealer` | `Individual` |
| `transmission` | `Manual` or `Automatic` | `Manual` |
| `owner` | `Test Drive Car`, `First Owner`, `Second Owner`, `Third Owner`, or `Fourth & Above Owner` | `First Owner` |
| `mileage` | Fuel efficiency, stored as text with units (`kmpl` or `km/kg`) | `23.4 kmpl` |
| `engine` | Engine displacement, stored as text (`CC`) | `1248 CC` |
| `max_power` | Maximum power, stored as text (`bhp`) | `74 bhp` |
| `torque` | Torque as free text in Nm or kgm, with an RPM value | `190Nm@ 2000rpm` |
| `seats` | Number of seats | `5` |

The raw data contains **1,202 exact duplicate rows** and **1,100 missing values** in total, concentrated in `torque`, `seats`, `engine`, `mileage`, and `max_power`.

## 5. Project Structure

```text
used-car-price-prediction/
├── data/
│   └── car_details_v3.csv          # Raw dataset (unchanged)
├── notebooks/
│   ├── Proj_v3.ipynb               # Full pipeline: EDA, cleaning, features, models, cross-validation
│   └── Car_Models_Overview.ipynb   # Results dashboard, read from Proj_v3.ipynb outputs
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## 6. Data Preprocessing

### 6.1 Cleaning (`Proj_v3.ipynb`, "Data Cleaning")

| Step | What is done |
| :--- | :--- |
| Duplicates | Removes 1,202 exact duplicate rows. |
| Text to numbers | Strips `kmpl`, `km/kg`, `CC`, and `bhp` from `mileage`, `engine`, and `max_power`, then converts them to numeric values. |
| Brand | Takes the first word of `name` as `brand`. |
| Illogical zeros | Replaces `0` in `mileage` and `max_power` with missing values, so they are imputed rather than treated as real measurements. |
| Outliers | Removes rows with `km_driven > 1,000,000` (2 rows). The largest remaining value is 577,414 km. |
| Torque | Extracts the numeric value from `torque` and converts kgm to Nm (× 9.8). |

After cleaning, the dataset has **6,924 rows**. Missing values remain in `mileage` (223), `engine` (208), `max_power` (209), `seats` (208), and `torque_nm` (209); the pipeline imputes them.

### 6.2 Feature engineering

| Feature | Definition | Reason |
| :--- | :--- | :--- |
| `vehicle_age` | `REFERENCE_YEAR − year`, where `REFERENCE_YEAR = 2020` | Older cars generally sell for less. |
| `model_name` | Second word of `name` | Captures the specific model. |
| `brand` | First word of `name` | Captures manufacturer segment. |
| `power_per_cc` | `max_power / engine` | Power per unit of displacement. |
| `km_per_year` | `km_driven / (vehicle_age + 1)` | Average usage intensity; `+ 1` avoids division by zero. |
| `owner_rank` | Ordinal mapping of `owner`: 0 = Test Drive, 1 = First, 2 = Second, 3 = Third, 4 = Fourth & Above | Keeps the order of ownership history. |
| `torque_nm` | Parsed from `torque`, in Nm | One unit for all cars. |

**Reference year.** `vehicle_age` is measured against 2020, the latest model year in the dataset, which is the snapshot year of the listings. The value is taken from the data (`int(df['year'].max())`) rather than the calendar. Using the current year would change every car's age and every saved result over time.

### 6.3 Pipeline architecture

The raw model inputs are split first. All statistics used by the preprocessing (medians, scaling parameters, category handling) are fitted on training data only, and test data is transformed with those fitted values. This is done by a single `ColumnTransformer` inside each model's `Pipeline`, so the same procedure is applied for every model:

| Column group | Columns | Steps |
| :--- | :--- | :--- |
| Numeric (10) | `km_driven`, `mileage`, `engine`, `max_power`, `seats`, `torque_nm`, `vehicle_age`, `power_per_cc`, `km_per_year`, `owner_rank` | `SimpleImputer(strategy="median")` → `StandardScaler()` |
| Categorical (5) | `fuel`, `seller_type`, `transmission`, `brand`, `model_name` | `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(drop="first", handle_unknown="ignore")` |

```python
preprocessor = ColumnTransformer(
    transformers=[
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]), num_cols),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False))
        ]), cat_cols),
    ]
)
```

On this dataset, the categorical columns have no missing values, so the categorical imputer is a safeguard for new data and does not change the current results. The simple linear regression uses only `max_power`, with its own median imputer and scaler.

### 6.4 Targets

- **Regression:** `selling_price`.
- **Binary class:** `1` if the price is at or above the mean of the training split, else `0`.
- **Three-tier class:** Low, Medium, and High, from the terciles (`pd.qcut`, q = 3) of the training split. The outer bin edges are opened to ±∞ so that every test value is assigned a tier.

## 7. Exploratory Data Analysis (EDA)

The EDA section of `Proj_v3.ipynb` covers:

- Dataset shape, data types, descriptive statistics, unique counts, and missing-value percentages.
- Boxplots and histograms of `selling_price`, `km_driven`, `mileage`, `engine`, and `max_power`, drawn on the cleaned data.
- Count plots for `fuel`, `seller_type`, `transmission`, and `owner`, and the top 10 car brands.
- Average selling price by each categorical feature.
- Scatter plots of `selling_price` against `year`, `km_driven`, and `max_power`.

The figures are shown in the notebook outputs.

## 8. Machine Learning Models

### 8.1 Regression (target: `selling_price`)

| Model | Configuration |
| :--- | :--- |
| Simple Linear Regression | `max_power` only |
| Multiple Linear Regression | Full preprocessed feature set |
| Ridge Regression | `alpha = 10`, trained on `log1p(selling_price)`; predictions are returned with `expm1` |
| Random Forest Regressor | `n_estimators = 200`, `random_state = 42` |

### 8.2 Classification

| Model | Task | Configuration |
| :--- | :--- | :--- |
| Logistic Regression | Binary | `max_iter = 1000` |
| Decision Tree | Low / Medium / High | `max_depth = 8`, `min_samples_leaf = 5`, `random_state = 42` |
| K-Nearest Neighbors | Low / Medium / High | `n_neighbors = 7`, `weights = "distance"`, `metric = "manhattan"` |
| Gaussian Naive Bayes | Low / Medium / High | Numeric features only, with median imputation and scaling |
| Support Vector Machine | Low / Medium / High | RBF kernel, `C = 10`, `gamma = "scale"`, `random_state = 42` |

## 9. Model Evaluation Metrics

**Held-out test split.** The data is split 80% training and 20% test (`test_size = 0.2`, `random_state = 42`), giving **1,385 test samples**. All models are fitted on the training part only and evaluated once on the test part.

- Regression: R², MAE, and RMSE. R² is reported for all four regression models; MAE and RMSE are printed for the two linear models.
- Classification: accuracy for all classifiers. Precision, recall, and F1 are printed per class (Low, Medium, High) for the SVM.

**5-fold cross-validation.** The same models are evaluated with `KFold(n_splits=5, shuffle=True, random_state=42)` on the full cleaned dataset. For every fold, the preprocessing, the binary threshold, and the tier edges are recomputed from the training part of that fold. Results are reported as mean and standard deviation across folds (sample standard deviation). The cross-validation is a stability check and does not replace the test-split evaluation.

## 10. Results and Comparison

### 10.1 Regression

**Held-out test split** (from the notebook output):

| Model | R² | MAE | RMSE |
| :--- | :---: | :---: | :---: |
| Simple Linear Regression | 0.4622 | 232,709 | 413,161 |
| Multiple Linear Regression | 0.7789 | 112,260 | 264,905 |
| Ridge Regression | **0.8691** | not printed | not printed |
| Random Forest Regressor | **0.9291** | not printed | not printed |

**5-fold cross-validation** (mean ± standard deviation):

| Model | R² | MAE | RMSE |
| :--- | :---: | :---: | :---: |
| Simple Linear Regression | 0.4684 ± 0.0385 | 225,000 ± 7,397 | 375,944 ± 33,075 |
| Multiple Linear Regression | 0.8101 ± 0.0259 | 109,025 ± 5,823 | 226,014 ± 37,574 |
| Ridge Regression | 0.8782 ± 0.0210 | 81,884 ± 3,036 | 178,907 ± 14,316 |
| Random Forest Regressor | **0.8994 ± 0.0329** | **76,823 ± 4,479** | **163,414 ± 38,920** |

Random Forest achieves the highest R² on both the test split and in cross-validation. Its R² varies more across folds (±0.033) than Ridge's (±0.021), so the advantage is not identical in every fold.

### 10.2 Classification

**Binary (Below vs. at or above the training mean):**

| Model | Test accuracy | 5-fold CV accuracy |
| :--- | :---: | :---: |
| Logistic Regression | **93.00%** | 0.9262 ± 0.0043 |

**Three tiers (Low / Medium / High):**

| Model | Test accuracy | 5-fold CV accuracy |
| :--- | :---: | :---: |
| SVM (RBF) | **85.20%** | **0.8510 ± 0.0054** |
| KNN (k = 7, distance-weighted) | 84.69% | 0.8291 ± 0.0154 |
| Decision Tree (max depth 8) | 83.54% | 0.8222 ± 0.0114 |
| Gaussian Naive Bayes | 67.44% | 0.6799 ± 0.0209 |

The SVM is the best three-tier classifier on both evaluations. The test split has 1,385 samples, so differences of about one percentage point between models are within the cross-validation spread and should not be read as clear rankings.

### 10.3 Overview dashboard

`Car_Models_Overview.ipynb` reads the printed results from the saved outputs of `Proj_v3.ipynb` (test-split scores, not cross-validation). It does not retrain any model. If `Proj_v3.ipynb` has no saved outputs, it displays previously recorded values and prints a notice saying so.

## 11. Technologies and Libraries

| Library | Use |
| :--- | :--- |
| Python 3.12 | Language (tested version) |
| pandas 3.0 | Loading, cleaning, and feature engineering |
| NumPy 2.5 | Numeric operations, log transform |
| Matplotlib 3.11 and Seaborn 0.13 | EDA plots |
| scikit-learn 1.9 | Pipelines, imputers, scalers, encoders, models, metrics, cross-validation |
| IPython 9 | Notebook display (`display`, `HTML`) in the overview |
| ipykernel and Jupyter | Running the notebooks |

## 12. Installation Instructions

Requirements: Python 3.12 is the tested version.

```bash
git clone https://github.com/<your-username>/used-car-price-prediction.git
cd used-car-price-prediction

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

## 13. How to Run the Project

The data path is resolved automatically, so the notebooks run from the project root or from the `notebooks/` folder.

1. Launch Jupyter from the project root:

   ```bash
   jupyter notebook
   ```

2. Open `notebooks/Proj_v3.ipynb` and run **Kernel → Restart & Run All**. This runs the EDA, cleaning, models, and cross-validation. It takes about one minute on the tested environment.

3. Open `notebooks/Car_Models_Overview.ipynb` and run it. It reads the results printed by `Proj_v3.ipynb`, so run step 2 first.

Alternatively, execute the notebooks from the command line (from the project root):

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/Proj_v3.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/Car_Models_Overview.ipynb
```

**Testing.** Both notebooks were executed end to end with the runner `nbclient` on Python 3.12 with the versions listed in `requirements.txt`, with no errors. The test-split results reproduced the values saved in the previous version of the notebook. The notebooks were not run through the Jupyter interface itself, and the overview dashboard layout was not checked in a browser.

## 14. Future Improvements

- **Hyperparameter tuning** with `GridSearchCV` or `RandomizedSearchCV`, using the cross-validation folds. The current models use fixed settings that have not been tuned.
- **Gradient boosting** (XGBoost, LightGBM, or CatBoost), which often performs well on tabular data.
- **Per-class metrics for all classifiers.** Only the SVM currently prints precision, recall, and F1.
- **Stratified cross-validation** for the binary task, if the class balance is uneven.
- **Feature importance and explanation** with permutation importance or SHAP.
- **Saved models** with `joblib`, and a small app (Streamlit or Flask) for price estimates.
- **Unit tests** for the cleaning and feature-engineering functions.
- **Documented data source.** The origin and license of the dataset should be added here.

## 15. License

This project is licensed under the MIT License. See [`LICENSE`](LICENSE) for details.
