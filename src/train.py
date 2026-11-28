
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# -----------------------------------------
# 1. LOAD CLEANED DATASET
# -----------------------------------------

df = pd.read_csv(
    "data/processed/cleaned_dataset.csv",
    keep_default_na=False
)

X = df["combined_text"].astype(str)
y = df["label"]

print("Dataset loaded:", len(df))
print("\nClass distribution:")
print(y.value_counts())

# -----------------------------------------
# 2. TRAIN-TEST SPLIT
# -----------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# -----------------------------------------
# 3. DEFINE THREE MODELS
# -----------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),

    "Linear SVM": LinearSVC(
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=30,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

def create_pipeline(classifier):
    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                max_features=5000,
                ngram_range=(1, 2),
                min_df=2,
                sublinear_tf=True
            )
        ),
        ("classifier", classifier)
    ])

os.makedirs("models", exist_ok=True)
os.makedirs("results/evaluation", exist_ok=True)

# -----------------------------------------
# 4. CROSS-VALIDATION FOR MODEL SELECTION
# -----------------------------------------

print("\n" + "=" * 55)
print("CROSS-VALIDATION FOR MODEL SELECTION")
print("=" * 55)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

cv_results = []
pipelines = {}

for name, classifier in models.items():

    pipeline = create_pipeline(classifier)
    pipelines[name] = pipeline

    print("\nEvaluating:", name)

    scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1
    )

    mean_score = scores.mean()
    std_score = scores.std()

    print("Fold scores:", scores.round(4))
    print(f"Mean Macro F1: {mean_score:.4f}")
    print(f"Standard Deviation: {std_score:.4f}")

    cv_results.append({
        "Model": name,
        "Mean CV Macro F1": mean_score,
        "CV Standard Deviation": std_score
    })

cv_df = pd.DataFrame(cv_results)

cv_df = cv_df.sort_values(
    by="Mean CV Macro F1",
    ascending=False
)

cv_df.to_csv(
    "results/evaluation/cross_validation.csv",
    index=False
)

# Select model using training data cross-validation only
best_model_name = cv_df.iloc[0]["Model"]

print("\nSelected model using CV:", best_model_name)

# -----------------------------------------
# 5. TRAIN AND EVALUATE ALL THREE MODELS
# -----------------------------------------

print("\n" + "=" * 55)
print("FINAL HOLDOUT TEST EVALUATION")
print("=" * 55)

class_names = [
    "Suitable",
    "Partially Suitable",
    "Unsuitable"
]

test_results = []
trained_models = {}
test_predictions = {}

for name, pipeline in pipelines.items():

    print("\n" + "=" * 55)
    print("Training:", name)
    print("=" * 55)

    # Train on the full training set
    pipeline.fit(X_train, y_train)

    # Evaluate once on the untouched test set
    predictions = pipeline.predict(X_test)

    trained_models[name] = pipeline
    test_predictions[name] = predictions

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro Precision: {precision:.4f}")
    print(f"Macro Recall: {recall:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            labels=class_names,
            target_names=class_names,
            zero_division=0
        )
    )

    test_results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Macro Precision": precision,
        "Macro Recall": recall,
        "Test Macro F1": macro_f1
    })

    # Confusion matrix
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=class_names
    )

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()

    filename = name.lower().replace(" ", "_")

    plt.savefig(
        f"results/evaluation/{filename}_confusion_matrix.png"
    )

    plt.close()

# -----------------------------------------
# 6. SAVE MODEL COMPARISON
# -----------------------------------------

test_df = pd.DataFrame(test_results)

comparison_df = cv_df.merge(
    test_df,
    on="Model"
)

comparison_df = comparison_df.sort_values(
    by="Mean CV Macro F1",
    ascending=False
)

print("\n" + "=" * 55)
print("MODEL COMPARISON")
print("=" * 55)

print(comparison_df.to_string(index=False))

comparison_df.to_csv(
    "results/evaluation/model_comparison.csv",
    index=False
)

# -----------------------------------------
# 7. SAVE SELECTED MODEL
# -----------------------------------------

best_model = trained_models[best_model_name]

joblib.dump(
    best_model,
    "models/best_model.pkl"
)

print("\nSelected model:", best_model_name)
print("Selection basis: Highest mean CV Macro F1")
print("Saved model: models/best_model.pkl")

# -----------------------------------------
# 8. SAVE TEST PREDICTIONS FOR ERROR ANALYSIS
# -----------------------------------------

selected_predictions = test_predictions[best_model_name]

error_df = df.loc[X_test.index].copy()

error_df["actual_label"] = y_test
error_df["predicted_label"] = selected_predictions
error_df["correct_prediction"] = (
    error_df["actual_label"] == error_df["predicted_label"]
)

columns_to_save = [
    "job_role",
    "resume",
    "job_description",
    "resume_skills",
    "required_skills",
    "actual_label",
    "predicted_label",
    "correct_prediction"
]

error_df[columns_to_save].to_csv(
    "results/evaluation/test_predictions.csv",
    index=False
)

print("\nTest prediction records saved.")
print(
    "Incorrect predictions:",
    (~error_df["correct_prediction"]).sum()
)

print(
    "Correct predictions:",
    error_df["correct_prediction"].sum()
)

print("\nML TRAINING COMPLETED SUCCESSFULLY!")
