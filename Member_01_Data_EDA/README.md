# Member 01 — Data understanding, cleaning, and EDA

# Bank Marketing Conversion Prediction
## My Contribution: Problem Definition, Data Understanding & Data Cleaning

### 1. Problem Definition

#### Project Overview
This project aims to predict whether a bank customer will subscribe to a term deposit after a direct marketing campaign.

The dataset contains information about customers and their interactions with a Portuguese bank's marketing campaigns. By analyzing these features, the project aims to identify patterns that may help the bank understand customer behavior and improve its marketing strategy.

#### Problem Statement
Banks spend time and resources contacting potential customers through marketing campaigns. However, not all customers are interested in subscribing to term deposits.

The main problem is identifying customers who are more likely to subscribe, allowing the bank to make better marketing decisions and use its resources more efficiently.

#### Project Goal
- Understand the dataset and its features.
- Prepare reliable data for machine learning.
- Identify the target variable and input features.
- Detect and handle data quality issues.
- Preserve meaningful information while cleaning the dataset.

#### Machine Learning Task
- **Task:** Binary Classification
- **Target Variable:** `y`
- **Classes:**
  - `yes`: Customer subscribed to a term deposit.
  - `no`: Customer did not subscribe.

---

### 2. Data Understanding

#### Dataset Information

| Property | Description |
|---|---|
| Dataset Name | Bank Marketing |
| Source | UCI Machine Learning Repository |
| Dataset ID | 222 |
| File Used | `bank-full.csv` |
| Number of Records | 45,211 |
| Number of Features | 16 input features + 1 target |
| Target Column | `y` |
| Problem Type | Binary Classification |
| License | CC BY 4.0 |

**Dataset Source:**  
https://archive.ics.uci.edu/dataset/222/bank+marketing

#### Data Loading
The dataset is loaded using Pandas. The CSV file uses a semicolon (`;`) as its delimiter.

```python
import pandas as pd

df = pd.read_csv('bank-full.csv', sep=';')

print("Dataset Shape:", df.shape)
display(df.head())
```

#### Initial Data Exploration
The following operations are performed to understand the dataset structure and contents:

- Display the first and last records.
- Display random samples.
- Check the dataset shape.
- Inspect column names and data types.
- Generate descriptive statistics.
- Identify unique values in categorical columns.
- Understand the target variable distribution.

#### Target Variable

The target column is `y`, which represents whether a customer subscribed to a term deposit.

- `yes`: Successful subscription.
- `no`: No subscription.

The target distribution is examined to understand the class frequencies and identify possible class imbalance.

#### Important Features

| Feature | Description |
|---|---|
| `age` | Customer age |
| `job` | Customer occupation |
| `marital` | Marital status |
| `education` | Education level |
| `default` | Credit default status |
| `balance` | Average yearly account balance |
| `housing` | Housing loan status |
| `loan` | Personal loan status |
| `contact` | Contact communication type |
| `day` | Last contact day of the month |
| `month` | Last contact month |
| `duration` | Last contact call duration |
| `campaign` | Number of contacts during the current campaign |
| `pdays` | Days since the customer was last contacted in a previous campaign |
| `previous` | Number of contacts before the current campaign |
| `poutcome` | Outcome of the previous marketing campaign |
| `y` | Target variable |

---

### 3. Data Cleaning

The main objective of this stage is to improve data quality and prepare the dataset for the next stages of the machine learning pipeline.

An untouched copy of the original dataset is maintained to support before-and-after comparisons.

#### 3.1 Target and Input Features

- Identify `y` as the target variable.
- Separate the input features from the target.
- Review features that may cause data leakage.

**Data Leakage Consideration:**

The `duration` feature represents the duration of the last call. Since it is only known after the call ends, it is excluded when predicting subscription before contacting the customer.

The `campaign` feature is also excluded under the assumption that predictions are made before the current campaign starts.

#### 3.2 Target Distribution

Analyze the number and percentage of customers in each target class (`yes` and `no`) to understand the distribution of the prediction target.

#### 3.3 Missing and Unknown Values

- Check for actual missing values (`NaN`).
- Identify categorical values recorded as `unknown`.
- Calculate the count and percentage of unknown values.
- Investigate their meaning before deciding how to handle them.

**Important:** Unknown values are not automatically deleted or replaced. They may represent unavailable customer information and can still contain useful information.

#### 3.4 Duplicate Records

- Detect duplicated rows.
- Count duplicate records.
- Remove duplicates when appropriate.
- Compare the dataset size before and after handling duplicates.

#### 3.5 Invalid Values and Data Types

Inspect the dataset for invalid values and incorrect data types.

Special considerations:
- Negative account balances are valid and may represent overdrafts.
- `pdays = -1` indicates that the customer was not previously contacted; it is not an invalid value.
- Categorical columns are checked for inconsistent or unexpected values.

#### 3.6 Handling `pdays`

The original value `-1` indicates that no previous contact was recorded.

To make this information easier to interpret, a new feature is created before replacing `-1`:

```python
df['previously_contacted'] = (df['pdays'] != -1).astype(int)

df['pdays'] = df['pdays'].replace(-1, 0)
```

The new feature represents:

- `0`: Customer was not previously contacted.
- `1`: Customer was previously contacted.

The original dataset is preserved to avoid losing the original information.

#### 3.7 Outlier Detection

Numerical features are examined using descriptive statistics and boxplots.

The analysis focuses on identifying unusual values and understanding whether they are genuine observations or data errors.

Outliers are not automatically removed because extreme values may represent valid customer behavior.

#### 3.8 Before and After Cleaning

A comparison is performed to evaluate the effect of cleaning operations.

The comparison includes:
- Number of rows before and after cleaning.
- Number of columns before and after cleaning.
- Missing values.
- Duplicate records.
- Data types.
- Changes made to selected features.

The cleaned dataset is then prepared for the next project stages.

---

### 4. Deliverables of My Contribution

| Deliverable | Description |
|---|---|
| Problem Definition | Project overview, problem statement, and goal |
| Dataset Understanding | Dataset source, structure, features, and target |
| Initial Data Exploration | Samples, shape, data types, and statistics |
| Data Quality Analysis | Missing values, unknown values, and duplicates |
| Feature Review | Target, input features, and leakage considerations |
| Data Cleaning | Handling data quality issues and special values |
| Before/After Comparison | Evaluation of cleaning operations |
| Cleaned Dataset | Prepared dataset for the next project stages |

---

### 5. Tools and Libraries

- **Python:** Main programming language.
- **Pandas:** Data loading, exploration, and cleaning.
- **NumPy:** Numerical operations.
- **Matplotlib:** Data visualization.
- **Seaborn:** Statistical visualization.
- **Google Colab:** Notebook development and execution.

---

### 6. References

- UCI Machine Learning Repository – Bank Marketing Dataset:  
  https://archive.ics.uci.edu/dataset/222/bank+marketing

- Dataset Citation:  
  Moro, S., Cortez, P., & Rita, P. (2014). A Data-Driven Approach to Predict the Success of Bank Telemarketing. Decision Support Systems.

**Note:** This README documents only my assigned contribution: Problem Definition, Data Understanding, and Data Cleaning. Other project stages are handled by the remaining team members.
