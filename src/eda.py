
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# --------------------------------
# 1. LOAD DATASET
# --------------------------------

df = pd.read_csv("data/raw/resume_job_dataset.csv")

os.makedirs("results/eda", exist_ok=True)

sns.set_theme(style="whitegrid")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# --------------------------------
# 2. DATA QUALITY CHECK
# --------------------------------

print("\n========== DATA QUALITY CHECK ==========")

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate records:", df.duplicated().sum())

# --------------------------------
# 3. HANDLE EMPTY SKILL VALUES
# --------------------------------

df["resume_skills"] = df["resume_skills"].fillna("")
df["required_skills"] = df["required_skills"].fillna("")

def calculate_skill_coverage(row):

    resume_text = str(row["resume_skills"]).strip()
    required_text = str(row["required_skills"]).strip()

    resume_skills = (
        set(resume_text.split(", "))
        if resume_text else set()
    )

    required_skills = (
        set(required_text.split(", "))
        if required_text else set()
    )

    if len(required_skills) == 0:
        return 0.0

    matched = resume_skills.intersection(required_skills)

    return len(matched) / len(required_skills)


df["skill_coverage"] = df.apply(
    calculate_skill_coverage, axis=1
)

# --------------------------------
# 4. QUALIFICATION MATCH
# --------------------------------

df["qualification_match"] = (
    df["qualification"] == df["required_qualification"]
)

# --------------------------------
# 5. VISUALIZATION 1
# SUITABILITY DISTRIBUTION
# --------------------------------

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="label",
    order=[
        "Suitable",
        "Partially Suitable",
        "Unsuitable"
    ]
)

plt.title("Distribution of Candidate Suitability")
plt.xlabel("Suitability")
plt.ylabel("Number of Candidates")
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig("results/eda/1_label_distribution.png")
plt.close()

# --------------------------------
# 6. VISUALIZATION 2
# EXPERIENCE DISTRIBUTION
# --------------------------------

plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="experience",
    bins=8,
    kde=True
)

plt.title("Candidate Experience Distribution")
plt.xlabel("Years of Experience")
plt.ylabel("Number of Candidates")
plt.tight_layout()

plt.savefig("results/eda/2_experience_distribution.png")
plt.close()

# --------------------------------
# 7. VISUALIZATION 3
# SUITABILITY BY EXPERIENCE
# --------------------------------

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="experience",
    hue="label"
)

plt.title("Suitability by Candidate Experience")
plt.xlabel("Years of Experience")
plt.ylabel("Number of Candidates")
plt.tight_layout()

plt.savefig("results/eda/3_suitability_experience.png")
plt.close()

# --------------------------------
# 8. VISUALIZATION 4
# QUALIFICATION ANALYSIS
# --------------------------------

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="qualification_match",
    hue="label"
)

plt.title("Suitability by Qualification Match")
plt.xlabel("Qualification Matches")
plt.ylabel("Number of Candidates")
plt.tight_layout()

plt.savefig("results/eda/4_qualification_analysis.png")
plt.close()

# --------------------------------
# 9. VISUALIZATION 5
# SKILL COVERAGE ANALYSIS
# --------------------------------

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="label",
    y="skill_coverage"
)

plt.title("Skill Coverage Across Suitability Categories")
plt.xlabel("Suitability")
plt.ylabel("Required Skill Coverage")
plt.tight_layout()

plt.savefig("results/eda/5_skill_coverage.png")
plt.close()

# --------------------------------
# 10. STATISTICAL FINDINGS
# --------------------------------

print("\n========== EDA FINDINGS ==========")

# Finding 1
print("\n1. Suitability Distribution:")
print(
    df["label"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

# Finding 2
print("\n2. Experience Statistics:")
print(df["experience"].describe())

# Finding 3
print("\n3. Average Experience by Suitability:")
print(
    df.groupby("label")["experience"]
    .mean()
    .round(2)
)

# Finding 4
print("\n4. Qualification Match Rate:")
print(
    df.groupby("label")["qualification_match"]
    .mean()
    .round(3)
)

# Finding 5
print("\n5. Average Skill Coverage:")
print(
    df.groupby("label")["skill_coverage"]
    .mean()
    .round(3)
)

# Additional finding
print("\n6. Job Role Distribution:")
print(df["job_role"].value_counts())

# Correlation analysis
print("\n7. Correlation Matrix:")

correlation_columns = [
    "experience",
    "required_experience",
    "skill_coverage",
    "qualification_match"
]

print(
    df[correlation_columns]
    .corr(numeric_only=True)
    .round(2)
)

# --------------------------------
# 11. SAVE ANALYSIS DATA
# --------------------------------

df.to_csv(
    "data/processed/eda_processed.csv",
    index=False
)

print("\n====================================")
print("EDA COMPLETED SUCCESSFULLY!")
print("====================================")

print("\nGenerated visualizations:")

for file in sorted(os.listdir("results/eda")):
    print(" -", file)

print("\nProcessed dataset saved successfully!")
