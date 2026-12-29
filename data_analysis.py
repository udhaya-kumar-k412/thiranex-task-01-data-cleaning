
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ==========================================
# 1. PROJECT SETUP
# ==========================================

folder = Path(__file__).parent

df = pd.read_csv(folder / "raw_data.csv")

original_records = len(df)

print("Original Dataset Shape:", df.shape)

# Store initial data quality information
missing_before = df.isnull().sum()
duplicates_before = int(df.duplicated().sum())

# ==========================================
# 2. REMOVE EXISTING DUPLICATES
# ==========================================

df = df.drop_duplicates()

# ==========================================
# 3. HANDLE MISSING VALUES
# ==========================================

df["Age"] = df["Age"].fillna(df["Age"].median())

df["Salary"] = df["Salary"].fillna(df["Salary"].median())

# ==========================================
# 4. CONVERT DATA TYPES
# ==========================================

df["Join_Date"] = pd.to_datetime(
    df["Join_Date"],
    errors="coerce"
)

# ==========================================
# 5. DETECT AND HANDLE OUTLIERS
# ==========================================

outlier_report = {}

for column in ["Age", "Salary"]:

    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    outliers = (
        (df[column] < lower_limit) |
        (df[column] > upper_limit)
    )

    outlier_report[column] = int(outliers.sum())

    # Cap outlier values within acceptable limits
    df[column] = df[column].clip(
        lower=lower_limit,
        upper=upper_limit
    )

# ==========================================
# 6. REMOVE DUPLICATES CREATED AFTER CLEANING
# ==========================================

df = df.drop_duplicates()

# ==========================================
# 7. SAVE CLEANED DATASET
# ==========================================

df["Join_Date"] = df["Join_Date"].dt.strftime("%Y-%m-%d")

df.to_csv(
    folder / "cleaned_data.csv",
    index=False
)

# ==========================================
# 8. DATA VISUALIZATION
# ==========================================

sns.set_theme(style="whitegrid")

fig, axes = plt.subplots(
    2, 2,
    figsize=(14, 10)
)

# Chart 1: Employee count by department
sns.countplot(
    data=df,
    x="Department",
    ax=axes[0, 0]
)

axes[0, 0].set_title("Employee Count by Department")
axes[0, 0].set_xlabel("Department")
axes[0, 0].set_ylabel("Number of Employees")

# Chart 2: Salary distribution
sns.histplot(
    data=df,
    x="Salary",
    kde=True,
    ax=axes[0, 1]
)

axes[0, 1].set_title("Salary Distribution")
axes[0, 1].set_xlabel("Salary")

# Chart 3: Age distribution
sns.histplot(
    data=df,
    x="Age",
    bins=10,
    kde=True,
    ax=axes[1, 0]
)

axes[1, 0].set_title("Age Distribution")
axes[1, 0].set_xlabel("Age")

# Chart 4: Average salary by department
sns.barplot(
    data=df,
    x="Department",
    y="Salary",
    estimator="mean",
    errorbar=None,
    ax=axes[1, 1]
)

axes[1, 1].set_title("Average Salary by Department")
axes[1, 1].set_xlabel("Department")
axes[1, 1].set_ylabel("Average Salary")

plt.suptitle(
    "Thiranex Data Cleaning and Visualization Dashboard",
    fontsize=15
)

plt.tight_layout()

fig.savefig(
    folder / "data_visualization_dashboard.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# ==========================================
# 9. GENERATE DATA QUALITY REPORT
# ==========================================

report = f"""
THIRANEX DATA CLEANING PROJECT
========================================

1. DATASET INFORMATION

Original Records: {original_records}
Final Records: {len(df)}
Columns: {len(df.columns)}

2. MISSING VALUES BEFORE CLEANING

{missing_before.to_string()}

3. DUPLICATE RECORDS

Duplicates Removed Initially: {duplicates_before}
Remaining Duplicate Records: {df.duplicated().sum()}

4. OUTLIERS DETECTED

{outlier_report}

5. MISSING VALUES AFTER CLEANING

{df.isnull().sum().to_string()}

6. FINAL DATASET STATISTICS

{df.describe().to_string()}

7. DEPARTMENT DISTRIBUTION

{df["Department"].value_counts().to_string()}

8. FINAL DATA QUALITY CHECK

Total Missing Values: {df.isnull().sum().sum()}
Total Duplicate Records: {df.duplicated().sum()}

PROJECT STATUS: COMPLETED
========================================
"""

with open(
    folder / "data_quality_report.txt",
    "w"
) as file:

    file.write(report)

# ==========================================
# 10. DISPLAY FINAL RESULTS
# ==========================================

print("\nDATA CLEANING COMPLETED!")

print("\nCleaned Dataset:")
print(df.head())

print("\nFinal Records:", len(df))

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

print("\nRemaining Duplicate Records:")
print(df.duplicated().sum())

print("\nOutliers Detected:")
print(outlier_report)

print("\nOUTPUT FILES GENERATED:")
print("1. cleaned_data.csv")
print("2. data_visualization_dashboard.png")
print("3. data_quality_report.txt")

print("\nPROJECT STATUS: COMPLETED")
