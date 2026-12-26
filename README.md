# Loan Default Prediction — LendingClub (Data Mining Project)

Predicting whether a LendingClub loan will be **Fully Paid** or **Charged Off** (defaulted), using real loan data from 2007–2018.
The project covers the full data-mining pipeline: loading a large dataset, exploratory analysis, data cleaning, feature engineering, classification, and evaluation.

**Algorithms:** Decision Tree (plain & class-balanced) and Gaussian Naive Bayes.

---

## Dataset

- **Source:** [Lending Club Loan Data — Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club)
- **File used:** `accepted_2007_to_2018Q4.csv.gz` (all accepted loans, 2007 – 2018 Q4)
- **After keeping only finished loans:** **1,345,310 loans**
  - Fully Paid: 1,076,751 (80%)
  - Charged Off: 268,559 (20%)
- **27 columns** selected (loan amount, term, interest rate, grade, income, DTI, FICO score, credit history, etc.)

> The dataset is too large for GitHub (over 100 MB), so it is **not included** in this repository.
> Download it from the Kaggle link above and place the file next to the notebook.

---

## Pipeline

### 1. Loading a big file
The compressed CSV is read in **chunks of 200,000 rows**, keeping only loans with a final status (`Fully Paid` / `Charged Off`).
The filtered result is saved as `loans_sample.csv` so later runs load instantly.

### 2. Exploratory Data Analysis
- Class distribution (the data is imbalanced: 80% / 20%)
- Default rate by loan grade (A → G)
- Columns with the most missing values

![EDA](images/eda_class_and_grade.png)

### 3. Data Cleaning & Feature Engineering
| Step | What was done |
|---|---|
| Duplicates | Checked and removed (0 found) |
| Target | `Charged Off` → 1, `Fully Paid` → 0 |
| `term` | `" 36 months"` → `36` |
| `emp_length` | `"10+ years"` → `10`, `"< 1 year"` → `0` |
| Dates | `issue_d` and `earliest_cr_line` → new feature **`credit_history_years`** |
| FICO | Average of `fico_range_low` and `fico_range_high` → **`fico`** |
| `grade` | Ordinal encoding (A = 1 … G = 7) |
| Outliers | Clipped to the 0.1% – 99.9% range (income, revolving balance, DTI, …) |
| Missing values | Filled with the median |
| Categorical columns | One-hot encoding (`home_ownership`, `verification_status`, `purpose`, `application_type`); `addr_state` dropped (too many values) |

Result: **1,345,310 rows × 40 features**, no missing values.

### 4. Modeling
- Train / test split: **80% / 20%**, stratified, `random_state = 42`
- **Decision Tree (plain):** `max_depth=8`, `min_samples_leaf=200`
- **Decision Tree (balanced):** same, with `class_weight="balanced"` to handle the class imbalance
- **Gaussian Naive Bayes**

---

## Results

Test set: 269,062 loans. Baseline (always predict *Fully Paid*): **80.0% accuracy**.

| Model | Accuracy | ROC-AUC | Precision (Charged Off) | Recall (Charged Off) | F1 (Charged Off) |
|---|---|---|---|---|---|
| Decision Tree (plain) | **0.802** | 0.704 | **0.536** | 0.060 | 0.108 |
| Decision Tree (balanced) | 0.636 | **0.705** | 0.310 | **0.668** | **0.423** |
| Naive Bayes | 0.764 | 0.693 | 0.395 | 0.340 | 0.366 |

![Confusion matrices](images/confusion_matrices.png)

![ROC curves](images/roc_curves.png)

![Model comparison](images/metrics_comparison.png)

### Key findings
- **Accuracy is misleading here.** The plain tree reaches 80% accuracy, almost the same as always guessing "Fully Paid", because it catches only **6%** of the defaulted loans.
- **Balancing the classes changes everything.** The balanced tree catches **67% of defaults** (recall), with the best F1 and ROC-AUC, so it is the most useful model for a lender, whose goal is to spot risky loans.
- **Naive Bayes** sits in between: higher accuracy than the balanced tree, but it misses about two thirds of the defaults.

### What drives default?
The loan **grade** is by far the strongest predictor of default, followed by the loan **term** (36 vs 60 months), the number of mortgage accounts, the debt-to-income ratio (**DTI**), the **interest rate** and the **FICO** score.

Feature importances of the balanced decision tree, and the top of the tree itself:

![Feature importance](images/feature_importance.png)

![Decision tree](images/decision_tree.png)

---

## How to run

```bash
pip install pandas numpy matplotlib scikit-learn jupyter
```

1. Download `accepted_2007_to_2018Q4.csv.gz` from Kaggle and put it in the same folder as the notebook.
   (In the notebook the file name is set in the variable `FN` at the top; change it if your file name is different.)
2. Open the notebook and run all cells:
   ```bash
   jupyter notebook DataMiningProject.ipynb
   ```
3. The first run reads the full dataset in chunks and saves `loans_sample.csv`; later runs load that file directly.

---

## Files

| File | Description |
|---|---|
| `DataMiningProject.ipynb` | The full notebook: loading, EDA, cleaning, modeling, evaluation |
| `images/` | Charts produced by the notebook |

---

*Data Mining course project.*
