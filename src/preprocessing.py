
import pandas as pd
import re
import os

# --------------------------------
# 1. LOAD DATASET
# --------------------------------

input_path = "data/raw/resume_job_dataset.csv"
output_path = "data/processed/cleaned_dataset.csv"

df = pd.read_csv(input_path)

print("Original dataset shape:", df.shape)

# --------------------------------
# 2. HANDLE MISSING VALUES
# --------------------------------

# Empty resume skills are valid:
# they mean no skills were listed.
df["resume_skills"] = df["resume_skills"].fillna("")

# Other text fields
text_columns = [
    "resume",
    "job_description",
    "job_role",
    "required_skills",
    "qualification",
    "required_qualification"
]

for column in text_columns:
    df[column] = df[column].fillna("").astype(str)

# --------------------------------
# 3. REMOVE EXACT DUPLICATES
# --------------------------------

before = len(df)

df = df.drop_duplicates().reset_index(drop=True)

after = len(df)

print("\nDuplicate records removed:", before - after)

# --------------------------------
# 4. TEXT CLEANING
# --------------------------------

def clean_text(text):

    text = str(text).lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", " ", text)

    # Remove special characters
    text = re.sub(r"[^a-z0-9+#.\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text)

    return text.strip()


df["clean_resume"] = df["resume"].apply(clean_text)

df["clean_job_description"] = (
    df["job_description"].apply(clean_text)
)

# --------------------------------
# 5. CREATE COMBINED TEXT
# --------------------------------

df["combined_text"] = (
    df["clean_resume"] + " " +
    df["clean_job_description"]
)

# --------------------------------
# 6. VALIDATE DATA
# --------------------------------

print("\nRemaining missing values:")
print(df.isnull().sum().sum())

print("\nCleaned dataset shape:", df.shape)

print("\nLabel distribution:")
print(df["label"].value_counts())

# --------------------------------
# 7. SAVE CLEANED DATASET
# --------------------------------

os.makedirs("data/processed", exist_ok=True)

df.to_csv(output_path, index=False)

print("\nPreprocessing completed successfully!")
print("Saved to:", output_path)
