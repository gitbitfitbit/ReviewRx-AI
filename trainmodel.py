
import json
import time
import joblib
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

# 1. Load dataset
df = pd.read_csv(
    "yelp_labelled.txt",
    sep="\t",
    header=None,
    names=["review", "sentiment"]
)

# 2. Clean dataset
df = df.dropna()
df["review"] = df["review"].str.strip()
df = df[df["review"] != ""]

# Remove duplicate reviews
df["normalized"] = df["review"].str.lower()
df = df.drop_duplicates(subset=["normalized"])

X = df["review"]
y = df["sentiment"].astype(int)

print("Total usable reviews:", len(df))
print("Class distribution:")
print(y.value_counts())

# 3. Split dataset: 60% train, 20% validation,
# and 20% final test
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.4,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.5,
    random_state=42,
    stratify=y_temp
)

print("Training reviews:", len(X_train))
print("Validation reviews:", len(X_val))
print("Testing reviews:", len(X_test))

# 4. Define three ML algorithms
algorithms = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),
    "Linear SVM": LinearSVC(random_state=42)
}

results = {}
trained_models = {}

# 5. Train and compare algorithms
for name, algorithm in algorithms.items():

    print("\nTraining:", name)

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            max_features=5000,
            sublinear_tf=True
        )),
        ("classifier", algorithm)
    ])

    start = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start

    predictions = model.predict(X_val)

    results[name] = {
        "accuracy": float(
            accuracy_score(y_val, predictions)
        ),
        "precision": float(
            precision_score(
                y_val, predictions,
                average="macro",
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_val, predictions,
                average="macro",
                zero_division=0
            )
        ),
        "f1_score": float(
            f1_score(
                y_val, predictions,
                average="macro",
                zero_division=0
            )
        ),
        "training_time": round(training_time, 4)
    }

    trained_models[name] = model

    print(results[name])

# 6. Select best model using validation F1-score
best_name = max(
    results,
    key=lambda name: results[name]["f1_score"]
)

best_model = trained_models[best_name]

print("\nBest model:", best_name)

# 7. Refit selected model on training + validation
best_model.fit(
    pd.concat([X_train, X_val]),
    pd.concat([y_train, y_val])
)

# 8. Evaluate on untouched final test set
test_predictions = best_model.predict(X_test)

matrix = confusion_matrix(
    y_test, test_predictions,
    labels=[0, 1]
)

test_metrics = {
    "accuracy": float(
        accuracy_score(y_test, test_predictions)
    ),
    "precision": float(
        precision_score(
            y_test, test_predictions,
            average="macro",
            zero_division=0
        )
    ),
    "recall": float(
        recall_score(
            y_test, test_predictions,
            average="macro",
            zero_division=0
        )
    ),
    "f1_score": float(
        f1_score(
            y_test, test_predictions,
            average="macro",
            zero_division=0
        )
    ),
    "confusion_matrix": matrix.tolist()
}

print("\nFinal test results:")
print(test_metrics)

print("\nClassification report:")
print(classification_report(
    y_test,
    test_predictions,
    labels=[0, 1],
    target_names=["Negative", "Positive"],
    zero_division=0
))

# 9. Save the trained model
joblib.dump(
    best_model,
    "sentiment_model.pkl"
)

# 10. Save measured evaluation results
report = {
    "dataset_size": len(df),
    "training_size": len(X_train),
    "validation_size": len(X_val),
    "testing_size": len(X_test),
    "best_model": best_name,
    "validation_results": results,
    "test_results": test_metrics
}

with open(
    "ml_results.json", "w",
    encoding="utf-8"
) as file:
    json.dump(report, file, indent=4)

# 11. Generate confusion matrix
display = ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=["Negative", "Positive"]
)

display.plot(cmap="Blues")

plt.title(best_name + " - Final Test Set")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=200)
plt.close()

# 12. Generate algorithm comparison chart
comparison = pd.DataFrame(results).T

comparison[
    ["accuracy", "precision", "recall", "f1_score"]
].plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("ML Algorithm Validation Comparison")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("model_comparison.png", dpi=200)
plt.close()

print("\nTraining completed successfully.")
print("Saved sentiment_model.pkl")
print("Saved ml_results.json")
print("Saved confusion_matrix.png")
print("Saved model_comparison.png")
