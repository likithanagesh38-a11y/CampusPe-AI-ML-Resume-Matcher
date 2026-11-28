
import pandas as pd

df = pd.read_csv("data/processed/cleaned_dataset.csv")

# Reconstruct the scoring formula
df["reconstructed_score"] = (
    0.65 * df["skill_coverage"]
    + 0.20 * df["experience_match"]
    + 0.15 * df["qualification_match"]
)

# Check score consistency
df["score_difference"] = (
    df["synthetic_score"] - df["reconstructed_score"]
).abs()

# Reconstruct expected labels
def expected_label(score):
    if score >= 0.72:
        return "Suitable"
    elif score >= 0.38:
        return "Partially Suitable"
    return "Unsuitable"

df["expected_label"] = df["synthetic_score"].apply(
    expected_label
)

print("=" * 55)
print("SYNTHETIC GROUND-TRUTH VERIFICATION")
print("=" * 55)

print("\nMaximum score difference:")
print(df["score_difference"].max())

print("\nRecords within rounding tolerance:")
print((df["score_difference"] <= 0.001).sum())

print("\nLabel agreement:")
print(
    (df["label"] == df["expected_label"]).mean() * 100,
    "%"
)

print("\nLabel disagreements:")
print(
    df[df["label"] != df["expected_label"]][
        ["synthetic_score", "label", "expected_label"]
    ]
)

print("\nVERIFICATION COMPLETED")
