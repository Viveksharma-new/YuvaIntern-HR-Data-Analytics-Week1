# %% [markdown]
# # Week 1: HR Data Collection, Cleaning & Validation
# **Objective:** Simulate a realistic 1,000-row messy HR dataset, perform systematic data cleaning, validate data integrity, and export the cleaned dataset for downstream analysis.

# %%
import os
import pandas as pd
import numpy as np

# Set random seed for reproducibility
np.random.seed(42)

# Create output directory
os.makedirs("data", exist_ok=True)

# %% [markdown]
# ## Step 1: Generate a Realistic 1,000-Row Messy HR Dataset
# We intentionally inject common real-world HR data issues:
# - Duplicate rows and duplicate Employee IDs
# - Missing values in Salary, Performance_Score, Department, and Attrition
# - Inconsistent text casing and spelling variations (e.g., "HR", "hr", "Human Resources")
# - Dirty salary strings with currency symbols and commas (e.g., "₹650,000")
# - Mixed date formats (YYYY-MM-DD, DD/MM/YYYY, MM-DD-YYYY)
# - Impossible numerical outliers (e.g., Age < 18 or Age > 70, negative tenure)

# %%
n_rows = 1000

# Base attributes
emp_ids = [f"EMP{str(i).zfill(4)}" for i in range(1001, 1001 + n_rows)]
first_names = ["Aarav", "Priya", "Rohan", "Sneha", "Vikram", "Ananya", "Karan", "Meera", "Rahul", "Neha"]
last_names = ["Sharma", "Verma", "Patel", "Gupta", "Singh", "Kumar", "Nair", "Joshi", "Mehta", "Das"]
names = [f"{np.random.choice(first_names)} {np.random.choice(last_names)}" for _ in range(n_rows)]

# Messy department & gender labels
dept_choices = [
    "Engineering", "engineering", "Engg", "HR", "hr", "Human Resources",
    "Sales", "SALES", "Finance", "Finance ", "Marketing", "Operations"
]
departments = np.random.choice(dept_choices, size=n_rows)

gender_choices = ["Male", "M", "male", "Female", "F", "female", "Non-Binary"]
genders = np.random.choice(gender_choices, size=n_rows, p=[0.35, 0.1, 0.05, 0.35, 0.1, 0.03, 0.02])

education_levels = np.random.choice(
    ["Bachelor's", "Master's", "PhD", "Diploma", "bachelors"],
    size=n_rows, p=[0.50, 0.30, 0.05, 0.10, 0.05]
)

# Numerical attributes
ages = np.random.randint(22, 60, size=n_rows).astype(float)
years_at_company = np.random.randint(0, 15, size=n_rows).astype(float)
perf_scores = np.random.choice([1.0, 2.0, 3.0, 4.0, 5.0], size=n_rows, p=[0.05, 0.10, 0.45, 0.30, 0.10])
attrition = np.random.choice(["Yes", "No", "yes", "NO", "N"], size=n_rows, p=[0.14, 0.76, 0.03, 0.04, 0.03])

# Salaries (in INR per annum) with messy string formatting on ~15% of rows
base_salaries = np.random.randint(350000, 1800000, size=n_rows)
salaries_messy = []
for sal in base_salaries:
    r = np.random.rand()
    if r < 0.10:
        salaries_messy.append(f"₹{sal:,}")
    elif r < 0.15:
        salaries_messy.append(f"INR {sal}")
    else:
        salaries_messy.append(str(sal))

# Hire dates with mixed formats
base_dates = pd.to_datetime(np.random.choice(pd.date_range("2015-01-01", "2026-10-01"), size=n_rows))
hire_dates_messy = []
for dt in base_dates:
    r = np.random.rand()
    if r < 0.60:
        hire_dates_messy.append(dt.strftime("%Y-%m-%d"))
    elif r < 0.85:
        hire_dates_messy.append(dt.strftime("%d/%m/%Y"))
    else:
        hire_dates_messy.append(dt.strftime("%b %d, %Y"))

# Assemble raw DataFrame
df_raw = pd.DataFrame({
    "Employee_ID": emp_ids,
    "Full_Name": names,
    "Age": ages,
    "Gender": genders,
    "Department": departments,
    "Education": education_levels,
    "Hire_Date": hire_dates_messy,
    "Years_At_Company": years_at_company,
    "Annual_Salary_INR": salaries_messy,
    "Performance_Score": perf_scores,
    "Attrition": attrition
})

# Inject missing values (NaN)
df_raw.loc[np.random.choice(n_rows, 45, replace=False), "Annual_Salary_INR"] = np.nan
df_raw.loc[np.random.choice(n_rows, 35, replace=False), "Performance_Score"] = np.nan
df_raw.loc[np.random.choice(n_rows, 25, replace=False), "Department"] = np.nan
df_raw.loc[np.random.choice(n_rows, 20, replace=False), "Age"] = np.nan
df_raw.loc[np.random.choice(n_rows, 15, replace=False), "Attrition"] = np.nan

# Inject impossible outliers
df_raw.loc[np.random.choice(n_rows, 8, replace=False), "Age"] = np.random.choice([12, 15, 95, 110], size=8)
df_raw.loc[np.random.choice(n_rows, 6, replace=False), "Years_At_Company"] = np.random.choice([-2, -1, 50], size=6)

# Inject exact duplicate rows (15 rows)
duplicates = df_raw.sample(n=15, random_state=42)
df_raw = pd.concat([df_raw, duplicates], ignore_index=True)

# Export raw dataset
raw_path = "data/raw_hr_data.csv"
df_raw.to_csv(raw_path, index=False)
print(f"Raw dataset saved to {raw_path} | Shape: {df_raw.shape}")

# %% [markdown]
# ## Step 2: Initial Data Inspection
# Inspect data types, missing values, and duplicate counts before cleaning.

# %%
df = pd.read_csv("data/raw_hr_data.csv")

print("--- RAW DATASET OVERVIEW ---")
print(f"Shape: {df.shape}")
print(f"Exact Duplicate Rows: {df.duplicated().sum()}")
print(f"Duplicate Employee IDs: {df['Employee_ID'].duplicated().sum()}")
print("\nMissing Values per Column:")
print(df.isnull().sum())
print("\nData Types:")
print(df.dtypes)

# %% [markdown]
# ## Step 3: Data Cleaning Pipeline
# 1. Remove duplicate records
# 2. Standardize categorical text & resolve spelling variations
# 3. Clean & cast numerical and currency columns
# 4. Parse mixed date formats into ISO `YYYY-MM-DD`
# 5. Handle impossible outliers
# 6. Impute missing values using domain-appropriate strategies

# %%
# 3.1 Remove exact duplicates and duplicate Employee_IDs
initial_rows = len(df)
df = df.drop_duplicates()
df = df.drop_duplicates(subset=["Employee_ID"], keep="first")
print(f"Removed {initial_rows - len(df)} duplicate rows. Remaining rows: {len(df)}")

# %%
# 3.2 Standardize text columns (strip whitespace, fix casing, map synonyms)
df["Full_Name"] = df["Full_Name"].astype(str).str.strip().str.title()

# Standardize Department
dept_map = {
    "engineering": "Engineering",
    "engg": "Engineering",
    "hr": "Human Resources",
    "human resources": "Human Resources",
    "sales": "Sales",
    "finance": "Finance",
    "marketing": "Marketing",
    "operations": "Operations"
}
df["Department"] = (
    df["Department"]
    .str.strip()
    .str.lower()
    .map(dept_map)
)

# Standardize Gender
gender_map = {
    "m": "Male", "male": "Male",
    "f": "Female", "female": "Female",
    "non-binary": "Non-Binary"
}
df["Gender"] = df["Gender"].str.strip().str.lower().map(gender_map)

# Standardize Education
edu_map = {
    "bachelor's": "Bachelor's",
    "bachelors": "Bachelor's",
    "master's": "Master's",
    "phd": "PhD",
    "diploma": "Diploma"
}
df["Education"] = df["Education"].str.strip().str.lower().map(edu_map)

# Standardize Attrition
attrition_map = {"yes": "Yes", "no": "No", "n": "No"}
df["Attrition"] = df["Attrition"].str.strip().str.lower().map(attrition_map)

# %%
# 3.3 Clean Annual_Salary_INR (remove '₹', 'INR', commas, whitespace) and convert to float
df["Annual_Salary_INR"] = (
    df["Annual_Salary_INR"]
    .astype(str)
    .str.replace(r"[^\d.]", "", regex=True)
    .replace("", np.nan)
    .astype(float)
)

# %%
# 3.4 Standardize Hire_Date to datetime (YYYY-MM-DD)
df["Hire_Date"] = pd.to_datetime(df["Hire_Date"], format="mixed", dayfirst=True)

# %%
# 3.5 Handle impossible outliers (convert to NaN so they get properly imputed)
# Valid working age: 18 to 65
invalid_age_mask = (df["Age"] < 18) | (df["Age"] > 65)
print(f"Flagged {invalid_age_mask.sum()} impossible Age outliers.")
df.loc[invalid_age_mask, "Age"] = np.nan

# Valid tenure: 0 to 40 years, and cannot exceed (Age - 18)
invalid_tenure_mask = (df["Years_At_Company"] < 0) | (df["Years_At_Company"] > 40)
print(f"Flagged {invalid_tenure_mask.sum()} impossible Tenure outliers.")
df.loc[invalid_tenure_mask, "Years_At_Company"] = np.nan

# %%
# 3.6 Impute Missing Values
# Categorical columns -> Mode (most frequent value)
df["Department"] = df["Department"].fillna(df["Department"].mode()[0])
df["Attrition"] = df["Attrition"].fillna(df["Attrition"].mode()[0])

# Numerical columns -> Median (grouped by Department for Salary to preserve pay structure)
df["Annual_Salary_INR"] = df.groupby("Department")["Annual_Salary_INR"].transform(
    lambda x: x.fillna(x.median())
)
df["Age"] = df["Age"].fillna(df["Age"].median()).round().astype(int)
df["Years_At_Company"] = df["Years_At_Company"].fillna(df["Years_At_Company"].median()).round().astype(int)
df["Performance_Score"] = df["Performance_Score"].fillna(df["Performance_Score"].median())

# Enforce logical consistency: Years_At_Company cannot exceed (Age - 18)
df["Years_At_Company"] = np.minimum(df["Years_At_Company"], df["Age"] - 18)

# %% [markdown]
# ## Step 4: Data Validation & Quality Assertions
# Verify zero missing values, zero duplicates, valid ranges, and clean categories.

# %%
assert df.isnull().sum().sum() == 0, "Error: Missing values still remain!"
assert df["Employee_ID"].is_unique, "Error: Duplicate Employee IDs found!"
assert df["Age"].between(18, 65).all(), "Error: Age out of valid range!"
assert (df["Years_At_Company"] >= 0).all(), "Error: Negative tenure found!"
assert (df["Annual_Salary_INR"] > 0).all(), "Error: Non-positive salary found!"

print("All validation assertions passed successfully!\n")

print("--- CLEANED DATASET SUMMARY STATISTICS ---")
display_cols = ["Age", "Years_At_Company", "Annual_Salary_INR", "Performance_Score"]
print(df[display_cols].describe().round(2))

print("\n--- STANDARDIZED CATEGORY COUNTS ---")
for col in ["Department", "Gender", "Education", "Attrition"]:
    print(f"\n{col}:\n{df[col].value_counts()}")

# %% [markdown]
# ## Step 5: Export Cleaned Dataset

# %%
# Format Hire_Date cleanly as YYYY-MM-DD string for CSV export
df["Hire_Date"] = df["Hire_Date"].dt.strftime("%Y-%m-%d")

cleaned_path = "data/cleaned_hr_data.csv"
df.to_csv(cleaned_path, index=False)
print(f"\nCleaned dataset exported to {cleaned_path} | Final Shape: {df.shape}")