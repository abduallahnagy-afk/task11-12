
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, recall_score, classification_report, confusion_matrix


# ---------- helpers to print the output neatly ----------
def print_title(text):
    print()
    print("=" * 70)
    print(" " + text)
    print("=" * 70)

def print_table(headers, rows):
    # width of each column = longest value in that column
    widths = [max(len(str(x)) for x in [h] + [r[i] for r in rows]) for i, h in enumerate(headers)]
    line = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    print(line)
    print("| " + " | ".join(str(h).ljust(w) for h, w in zip(headers, widths)) + " |")
    print(line)
    for r in rows:
        print("| " + " | ".join(str(x).ljust(w) for x, w in zip(r, widths)) + " |")
    print(line)


# ---------- 1. Load the dataset ----------
data = load_breast_cancer(as_frame=True)
df = data.frame
df["diagnosis"] = df["target"].map({0: "malignant", 1: "benign"})

print_title("1. DATASET")
print_table(["Item", "Value"], [
    ["Number of patients (rows)", len(df)],
    ["Number of features", len(data.feature_names)],
    ["Classes", "malignant, benign"],
    ["Missing values", int(df.isnull().sum().sum())],
])


# ---------- 2. Class balance ----------
counts = df["diagnosis"].value_counts()
print_title("2. PATIENTS PER DIAGNOSIS")
print_table(["Diagnosis", "Patients", "Percent", "Chart"], [
    [name, counts[name], f"{counts[name] / len(df):.1%}", "#" * round(counts[name] / 10)]
    for name in ["benign", "malignant"]
])


# ---------- 3. Key features by diagnosis ----------
key_features = ["mean radius", "mean texture", "mean concave points", "worst radius", "worst concave points"]
means = df.groupby("diagnosis")[key_features].mean()
print_title("3. AVERAGE OF KEY FEATURES BY DIAGNOSIS")
print_table(["Feature", "Benign", "Malignant"], [
    [f, f"{means.loc['benign', f]:.3f}", f"{means.loc['malignant', f]:.3f}"] for f in key_features
])


# ---------- 4. Split into training and testing sets ----------
X = df[data.feature_names]
y = df["diagnosis"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print_title("4. TRAIN / TEST SPLIT")
print_table(["Set", "Patients", "Percent"], [
    ["Training", len(X_train), "80%"],
    ["Testing", len(X_test), "20%"],
])


# ---------- 5. Train and compare three models ----------
models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
    "K-Nearest Neighbours (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
}

rows = []
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    cv = cross_val_score(model, X, y, cv=5)
    rows.append([name,
                 f"{accuracy_score(y_test, pred):.1%}",
                 f"{recall_score(y_test, pred, pos_label='malignant'):.1%}",
                 f"{cv.mean():.1%}",
                 f"{cv.std():.3f}"])

print_title("5. MODEL COMPARISON")
print_table(["Model", "Test accuracy", "Malignant recall", "5-fold CV mean", "CV std"], rows)
print("Malignant recall = how many of the real cancer cases the model found.")


# ---------- 6. Best model: detailed results ----------
best_name = "Logistic Regression"          # highest accuracy, recall and CV score in the table above
best = models[best_name]
y_pred = best.predict(X_test)
report = classification_report(y_test, y_pred, output_dict=True)

print_title("6. BEST MODEL: " + best_name.upper())
print_table(["Class", "Precision", "Recall", "F1-score", "Patients"], [
    [c, f"{report[c]['precision']:.3f}", f"{report[c]['recall']:.3f}", f"{report[c]['f1-score']:.3f}", int(report[c]["support"])]
    for c in ["malignant", "benign"]
] + [["Overall accuracy", "", "", f"{report['accuracy']:.3f}", len(y_test)]])


# ---------- 7. Confusion matrix ----------
cm = confusion_matrix(y_test, y_pred, labels=["malignant", "benign"])
print_title("7. CONFUSION MATRIX (test set)")
print_table(["", "Predicted malignant", "Predicted benign"], [
    ["Actually malignant", cm[0][0], cm[0][1]],
    ["Actually benign", cm[1][0], cm[1][1]],
])
print_table(["Result", "Count"], [
    ["Cancers found (true positives)", cm[0][0]],
    ["Cancers missed (false negatives)", cm[0][1]],
    ["False alarms (false positives)", cm[1][0]],
    ["Benign correctly identified", cm[1][1]],
])


# ---------- 8. Most important features ----------
coefs = best.named_steps["logisticregression"].coef_[0]
importance = pd.Series(abs(coefs), index=data.feature_names).sort_values(ascending=False).head(10)
print_title("8. TOP 10 MOST IMPORTANT FEATURES")
biggest = importance.iloc[0]
print_table(["Rank", "Feature", "Importance", "Chart"], [
    [i, f, f"{v:.3f}", "#" * round(v / biggest * 30)] for i, (f, v) in enumerate(importance.items(), start=1)
])
print("Importance = size of the Logistic Regression coefficient (bigger = more influence).")
