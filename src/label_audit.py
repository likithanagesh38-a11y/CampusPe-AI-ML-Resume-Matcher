
import pandas as pd

df = pd.read_csv("data/processed/cleaned_dataset.csv")

print("=" * 60)
print("CAMPUSPE DATASET AND LABEL AUDIT")
print("=" * 60)

# 1. Label distribution by job role
print("\n1. LABEL DISTRIBUTION BY JOB ROLE")

print(pd.crosstab(
    df["job_role"],
    df["label"],
    margins=True
))

# 2. Synthetic score by label
print("\n2. SYNTHETIC SCORE BY LABEL")

print(df.groupby("label")["synthetic_score"].agg([
    "count", "mean", "median", "min", "max"
]).round(3))

# 3. Feature correlations
print("\n3. NUMERIC FEATURE CORRELATIONS")

numeric_columns = [
    "skill_coverage",
    "experience_match",
    "qualification_match",
    "synthetic_score"
]

print(df[numeric_columns].corr().round(3))

# 4. Missing information
print("\n4. MISSING VALUES")

print(df.isnull().sum())

# 5. Unique job roles
print("\n5. JOB ROLES")

print("Total unique job roles:", df["job_role"].nunique())
print(df["job_role"].value_counts())

# 6. Label consistency
print("\n6. LABEL COUNTS")

print(df["label"].value_counts())

print("\nDATASET AUDIT COMPLETED")
