
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

df = pd.read_csv("data/processed/cleaned_dataset.csv")

os.makedirs("results/eda", exist_ok=True)

# 1. Suitability percentage by job role
role_analysis = pd.crosstab(
    df["job_role"],
    df["label"],
    normalize="index"
) * 100

print("\nSUITABILITY PERCENTAGE BY JOB ROLE")
print(role_analysis.round(2))

# 2. Visualize job-role suitability
role_analysis.plot(
    kind="bar",
    stacked=True,
    figsize=(10, 6)
)

plt.title("Suitability Distribution Across Job Roles")
plt.xlabel("Job Role")
plt.ylabel("Percentage (%)")
plt.xticks(rotation=25)
plt.legend(title="Suitability")
plt.tight_layout()

plt.savefig("results/eda/6_role_suitability.png")
plt.close()

# 3. Experience match by role
print("\nEXPERIENCE MATCH RATE BY JOB ROLE")

print(
    df.groupby("job_role")["experience_match"]
    .mean()
    .mul(100)
    .round(2)
)

# 4. Skill coverage by role
print("\nAVERAGE SKILL COVERAGE BY JOB ROLE")

print(
    df.groupby("job_role")["skill_coverage"]
    .mean()
    .round(3)
)

# 5. Missing extracted skills
print("\nMISSING RESUME SKILLS")

print("Missing:", df["resume_skills"].isna().sum())

print(
    "Missing percentage:",
    round(df["resume_skills"].isna().mean() * 100, 2),
    "%"
)

print("\nROLE ANALYSIS COMPLETED")
